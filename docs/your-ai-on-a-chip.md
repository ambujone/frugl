# Run your own AI on a microcontroller in 324 bytes of RAM

<a id="fit-your-own-ai-in-324-bytes-of-ram"></a>
**A model that watches a machine needs 324 bytes of RAM and one that writes text 174 KB, stack
included.** Both were measured in an emulator of the chip. You train on your laptop and get one C file
for a Raspberry Pi Pico 2, an ESP32-S3 or another microcontroller. frugl places every value before the
run, so you know if it fits before you buy the chip. Run this in the folder that [holds
`examples`](install.md#get-the-examples):

```
frugl build examples/chip/machine/machine.frugl --target c --budget 256KB -o chip
```

The last line it prints:

```
260 bytes of RAM in one static buffer, 2188 bytes of weights in flash
```

The C file allocates nothing and needs no math library. These numbers come from emulators of the chips and
not from a board: there each model gave the same bits as on an x86-64 Linux computer for 100 inputs.

<a id="train-it-and-flash-it"></a>
## Train a model and flash it to the chip

You need [frugl](install.md#install), Python and
[arduino-cli](https://arduino.github.io/arduino-cli/latest/installation/). Get the examples:

```
git clone --depth 1 https://github.com/ambujone/frugl && cd frugl/examples/chip
```

This one learns from 8,000 simulated readings of a machine to tell when it fails. `data.py` downloads
them and the training takes a few seconds:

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

Send it a line such as `0 298.9 309.1 2861 4.6 143` and it answers `fails`. The numbers are the
type of the product, two temperatures, turns a minute, torque and minutes of wear. arduino-cli counts
its own serial port and system into the memory. The model takes the 260 bytes of `machine.h`.

<a id="three-models-to-start-from"></a>
## Three models for a microcontroller

| Example | It does | Static buffer | Weights |
|---|---|---|---|
| [`machine`](../examples/chip/machine/machine.frugl) | tells from six readings if a machine fails. It finds 28 of the 68 failures in 2,000 new readings, with 10 false alarms | 260 bytes | 2 KB |
| [`motion`](../examples/chip/motion/motion.frugl) | tells walking, stairs, sitting, standing and lying apart from a motion sensor. 2,692 of 2,947 new windows right | 3.7 KB | 5 KB |
| [`story`](../examples/chip/story/story.frugl) | writes little stories with a sum, letter by letter, with 249,600 weights. 320 of 500 new ones end with the right number | 174 KB | 275 KB |

`story` keeps 256 letters in the memory inside the chip. It needs no extra memory chip.

<a id="your-own-model"></a>
## Run your own model on a microcontroller

Start from one of these or from a program that reads [your own columns](train-on-numbers.md#your-own-columns).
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
