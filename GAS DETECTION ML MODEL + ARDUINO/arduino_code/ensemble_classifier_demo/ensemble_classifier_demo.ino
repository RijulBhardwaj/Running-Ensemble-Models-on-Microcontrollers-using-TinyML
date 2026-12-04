// Gas-type classifier demo for the exported ensemble (see tml_model.h in this folder).
// The model takes TML_N_FEATURES sensor readings (MQ2, MQ3, MQ5, MQ6, MQ7, MQ8, MQ135 for the
// bundled model). The UNO has 6 analog pins and the repo's hardware only wires the MQ2 to A0,
// so this demo reads the feature vector from the serial monitor (9600 baud) as a comma-separated
// line, e.g.  710,365,407,409,574,652,376   and answers with the predicted class.
// To use a model you exported from the Streamlit app, replace tml_model.h with the downloaded file.
#include "tml_model.h"

void setup() {
  Serial.begin(9600);
  Serial.println(F("Send one line of comma-separated sensor readings."));
}

void loop() {
  if (!Serial.available()) return;
  float x[TML_N_FEATURES];
  for (int i = 0; i < TML_N_FEATURES; i++) x[i] = Serial.parseFloat();
  while (Serial.available()) Serial.read();  // drop the rest of the line
  float p[TML_N_CLASSES];
  tml_predict_proba(x, p);
  int c = tml_predict(x);
  Serial.print(F("class: "));
  Serial.println(TML_CLASS_NAMES[c]);
  for (int k = 0; k < TML_N_CLASSES; k++) {
    Serial.print(TML_CLASS_NAMES[k]);
    Serial.print(F(": "));
    Serial.println(p[k], 3);
  }
}
