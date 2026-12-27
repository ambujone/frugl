// Warns before a machine fails. Send six readings as a line over USB: type
// (0 low, 1 medium, 2 high), air and process temperature in kelvin, turns a
// minute, torque in Nm and minutes of wear, such as 0 298.9 309.1 2861 4.6 143
#include "machine.h"

void setup() {
  Serial.begin(115200);
  Serial.setTimeout(100);
}

void loop() {
  if (Serial.available() == 0) return;
  // The same numbers around 0 that data.py made for the training.
  const float middle[6] = {0, 300, 310, 1540, 40, 108};
  const float spread[6] = {1, 2, 1.5, 180, 10, 64};
  for (int i = 0; i < 6; i++) machine_x[i] = (Serial.parseFloat() - middle[i]) / spread[i];
  Serial.readStringUntil('\n');

  const float *score = machine_predict();
  Serial.println(score[1] > score[0] ? "will fail" : "runs on");
}
