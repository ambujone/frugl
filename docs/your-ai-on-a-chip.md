# Your own AI on a 5 dollar chip

**A model that writes text runs in 174 KB of RAM and one that watches a machine in 260 bytes.** You
train it on your laptop and get one C file for the chip. frugl counts every byte before the run, so
you know if it fits before you buy the chip:

```
frugl build machine/machine.frugl --target c --budget 256KB -o chip
```

```
260 bytes of RAM in one static buffer, 2188 bytes of weights in flash
```

The C file allocates nothing and needs no library. It gives the same bits on the chip as on an
x86-64 Linux computer.

## Train it and flash it

You need [frugl](guide.md#install), Python and
[arduino-cli](https://arduino.github.io/arduino-cli/latest/installation/). Get the examples:

```
git clone --depth 1 https://github.com/ambujone/frugl && cd frugl/examples/chip
```

This one learns from 8,000 readings of a machine to warn before it fails. `data.py` downloads them and
the training takes a few seconds:

```
python3 data.py machine
frugl train machine/machine.frugl --save machine/learned.safetensors
frugl build machine/machine.frugl --target c --load machine/learned.safetensors -o machine
```

`machine/` is now an Arduino sketch: `machine.c`, `machine.h` and `machine.ino`, which calls the
model. Set up your board once.

For a Raspberry Pi Pico 2:

```
arduino-cli config init
arduino-cli config add board_manager.additional_urls https://github.com/earlephilhower/arduino-pico/releases/download/global/package_rp2040_index.json
arduino-cli core update-index
arduino-cli core install rp2040:rp2040
```

For an ESP32-S3:

```
arduino-cli config init
arduino-cli config add board_manager.additional_urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
arduino-cli core update-index
arduino-cli core install esp32:esp32
```

Then make the file for the chip. `BOARD` is `rp2040:rp2040:rpipico2` for the Pico 2 and
`esp32:esp32:esp32s3:CDCOnBoot=cdc` for the ESP32-S3:

```
arduino-cli compile -b BOARD --output-dir flash machine
```

A new Pico 2 takes the file by drag and drop: hold its BOOTSEL button while you plug it in and copy
`flash/machine.ino.uf2` to the drive that shows up. Any board takes it over its port, which
`arduino-cli board list` shows:

```
arduino-cli upload -b BOARD --input-dir flash -p PORT machine
arduino-cli monitor -p PORT -c baudrate=115200
```

Send it a line such as `0 298.9 309.1 2861 4.6 143` and it answers `will fail`. The numbers are the
type of the product, two temperatures, turns a minute, torque and minutes of wear. arduino-cli counts
its own serial port and system into the memory. The model takes the 260 bytes of `machine.h`.

## Three models to start from

| Example | It does | RAM | Weights |
|---|---|---|---|
| [`machine`](../examples/chip/machine/machine.frugl) | warns before a machine fails, from six readings | 260 bytes | 2 KB |
| [`motion`](../examples/chip/motion/motion.frugl) | tells walking, stairs, sitting, standing and lying apart from a motion sensor. 2,692 of 2,947 new windows right | 3.7 KB | 5 KB |
| [`story`](../examples/chip/story/story.frugl) | writes little stories with a sum, letter by letter, with 249,600 weights. 320 of 500 new ones end with the right number | 174 KB | 275 KB |

`story` keeps 256 letters in the memory inside the chip. It needs no extra memory chip.

## Your own model

Start from one of these or from a program that reads [your own columns](guide.md#your-own-columns).
frugl names the line of anything that a chip cannot run. Call the model from your
own C or C++:

```c
#include "motion.h"

for (int i = 0; i < 128 * 9; i++)
    motion_x[i] = reading[i];       /* the column x of the batch */
const float *score = motion_predict();      /* MOTION_OUT numbers */
```

A model of text takes one token at a time and gives a score for each that may come next.
`story_chars` has the character of each token:

```c
const float *score = story_predict(token, pos);   /* pos counts from 0 */
```

- **Give it a budget.** `--budget 100KB` refuses a model that needs more and names the line to change,
  such as `const T = 128;` in line 6 instead of 256.
- **Make the weights smaller.** They take 8 bits each. `--weights q4` stores them in 4 bits.
- **Read a sensor in bytes.** Write `x as i8 as f32` in the program and the column takes a byte for each
  value in the memory of the chip.
