// Finishes the line that you send over USB, such as Anna has 12 pens. Anna
#include "story.h"

int token(char c) {
  for (int i = 0; i < STORY_OUT; i++)
    if (story_chars[i] == (uint8_t)c) return i;
  return 1;  // a space for a character that no story has
}

void setup() {
  Serial.begin(115200);
}

void loop() {
  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line.length() == 0) return;
  Serial.print(line);

  int pos = 0;
  const float *score = story_predict(token('\n'), pos++);
  for (unsigned i = 0; i < line.length() && score; i++) score = story_predict(token(line[i]), pos++);
  while (score) {  // up to the end of the line or of the memory
    int best = 0;
    for (int i = 1; i < STORY_OUT; i++)
      if (score[i] > score[best]) best = i;
    Serial.print((char)story_chars[best]);
    if (story_chars[best] == '\n') return;
    score = story_predict(best, pos++);
  }
  Serial.println();
}
