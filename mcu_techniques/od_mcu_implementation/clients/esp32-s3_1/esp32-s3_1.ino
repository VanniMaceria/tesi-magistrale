#include <Arduino.h>
#include <WiFi.h>
#include <ArduinoMqttClient.h>
#include <math.h>
#include "mnist_flash_dataset.h" // Dataset MNIST allocato in Flash
#include "model_weights.h"       // Solo per INPUT_SIZE / HIDDEN_SIZE / OUTPUT_SIZE (rete completa 784-32-10)
#include "wifi_credentials.h"
#include "iot_consumption_const.h"

// ============================================================================
// PROFILO ORDERED DROPOUT DEL CLIENT (fisso, deciso a compile time)
//   25 -> 8 neuroni nascosti | 50 -> 16 | 75 -> 24 | 100 -> 32 (rete completa)
// Deve coincidere con il p assegnato a questo client in server_od.py.
// ============================================================================
#define P_PERCENT 50

// ============================================================================
// CONFIGURAZIONE RETE E BROKER MQTT
// ============================================================================
const char* MQTT_SERVER = "10.59.21.81";
const int   MQTT_PORT   = 1883;
const char* CLIENT_ID   = "client_1";

// Topic per-client (il modello prunato dipende dal p del client)
char TOPIC_MODEL[64];    // IN : fl_od/<id>/model   (sotto-rete inviata dal server, NON retained)
char TOPIC_WEIGHTS[64];  // OUT: fl_od/<id>/weights (sotto-rete addestrata)

WiFiClient wifiClient;
MqttClient mqttClient(wifiClient);

// ==== ML CORE BEGIN =========================================================

// ----------------------------------------------------------------------------
// DIMENSIONI DELLA SOTTO-RETE (Ordered Dropout: solo lo strato nascosto si riduce)
// ----------------------------------------------------------------------------
#define HID_ACT ((HIDDEN_SIZE * P_PERCENT) / 100)
static_assert(HID_ACT >= 1, "P_PERCENT troppo basso: nessun neurone nascosto attivo");

#define N_W1   (INPUT_SIZE * HID_ACT)
#define N_W2   (HID_ACT * OUTPUT_SIZE)
#define N_BIAS (HID_ACT + OUTPUT_SIZE)
// Payload float32, little-endian: [ W1 (784 x h, [i][j]) | b1 (h) | W2 (h x 10, [j][k]) | b2 (10) ]
#define OD_BYTE_SIZE   ((N_W1 + HID_ACT + N_W2 + OUTPUT_SIZE) * sizeof(float))
// Baseline: rete completa (per confrontare la banda)
#define FULL_BYTE_SIZE ((INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE + HIDDEN_SIZE * OUTPUT_SIZE + OUTPUT_SIZE) * sizeof(float))

#define LEARNING_RATE 0.03f
#define LOCAL_EPOCHS  10
float current_lr = LEARNING_RATE;

// ----------------------------------------------------------------------------
// PESI DELLA SOTTO-RETE (ricevuti dal server, mai inizializzati in locale)
// ----------------------------------------------------------------------------
float W1[INPUT_SIZE][HID_ACT];
float b1[HID_ACT];
float W2[HID_ACT][OUTPUT_SIZE];
float b2[OUTPUT_SIZE];

// Buffer del forward/backward
float x_in[INPUT_SIZE];
float hidden_pre[HID_ACT];
float hidden_out[HID_ACT];
float output_probs[OUTPUT_SIZE];
float d_output[OUTPUT_SIZE];
float d_hidden[HID_ACT];

inline float relu(float x) { return x > 0.0f ? x : 0.0f; }

void softmax(float* input, float* output, int size) {
  float max_val = input[0];
  for (int i = 1; i < size; i++) if (input[i] > max_val) max_val = input[i];
  float sum = 0.0f;
  for (int i = 0; i < size; i++) { output[i] = expf(input[i] - max_val); sum += output[i]; }
  for (int i = 0; i < size; i++) output[i] /= sum;
}

// FLOPs per campione della sotto-rete (stessa convenzione di iot_consumption_const.h:
// 1 MAC = 2 FLOPs; con h=32 il totale è 153.414)
unsigned long long flops_per_sample_od() {
  unsigned long long h = HID_ACT, I = INPUT_SIZE, O = OUTPUT_SIZE;
  unsigned long long fwd = I * h * 2 + h + h + h * O * 2 + O + 30;
  unsigned long long bwd = h * O * 2 + O + h * O * 2 + h + I * h * 2 + h;
  unsigned long long upd = (I * h + h + h * O + O) * 2;
  return fwd + bwd + upd;
}

// ----------------------------------------------------------------------------
// FORWARD / BACKWARD / SGD sulla sotto-rete (float32)
// ----------------------------------------------------------------------------
void forward(const uint8_t* image_bytes) {
  for (int i = 0; i < INPUT_SIZE; i++) x_in[i] = (float)image_bytes[i] / 255.0f;

  for (int j = 0; j < HID_ACT; j++) {
    float sum = b1[j];
    for (int i = 0; i < INPUT_SIZE; i++) sum += x_in[i] * W1[i][j];
    hidden_pre[j] = sum;
    hidden_out[j] = relu(sum);
  }

  float logits[OUTPUT_SIZE];
  for (int k = 0; k < OUTPUT_SIZE; k++) {
    float sum = b2[k];
    for (int j = 0; j < HID_ACT; j++) sum += hidden_out[j] * W2[j][k];
    logits[k] = sum;
  }
  softmax(logits, output_probs, OUTPUT_SIZE);
}

float train_single_sample(const uint8_t* image_bytes, uint8_t label) {
  forward(image_bytes);
  float loss = -logf(output_probs[label] + 1e-7f);

  for (int k = 0; k < OUTPUT_SIZE; k++) d_output[k] = output_probs[k] - ((k == label) ? 1.0f : 0.0f);

  for (int j = 0; j < HID_ACT; j++) {
    float grad_sum = 0.0f;
    for (int k = 0; k < OUTPUT_SIZE; k++) grad_sum += d_output[k] * W2[j][k];
    d_hidden[j] = (hidden_pre[j] > 0.0f) ? grad_sum : 0.0f;
  }

  for (int k = 0; k < OUTPUT_SIZE; k++) {
    for (int j = 0; j < HID_ACT; j++) W2[j][k] -= current_lr * d_output[k] * hidden_out[j];
    b2[k] -= current_lr * d_output[k];
  }
  for (int j = 0; j < HID_ACT; j++) {
    for (int i = 0; i < INPUT_SIZE; i++) W1[i][j] -= current_lr * d_hidden[j] * x_in[i];
    b1[j] -= current_lr * d_hidden[j];
  }
  return loss;
}

float evaluate_test_set() {
  int correct = 0;
  for (int i = 0; i < NUM_TEST_SAMPLES; i++) {
    forward(test_images[i]);
    int pred = 0;
    float max_p = output_probs[0];
    for (int k = 1; k < OUTPUT_SIZE; k++) if (output_probs[k] > max_p) { max_p = output_probs[k]; pred = k; }
    if (pred == test_labels[i]) correct++;
  }
  return ((float)correct / NUM_TEST_SAMPLES) * 100.0f;
}

// Serializzazione / deserializzazione del payload float32 della sotto-rete
void pack_submodel(uint8_t* out) {
  size_t o = 0;
  memcpy(out + o, W1, sizeof(W1)); o += sizeof(W1);
  memcpy(out + o, b1, sizeof(b1)); o += sizeof(b1);
  memcpy(out + o, W2, sizeof(W2)); o += sizeof(W2);
  memcpy(out + o, b2, sizeof(b2));
}

void load_submodel(const uint8_t* in) {
  size_t o = 0;
  memcpy(W1, in + o, sizeof(W1)); o += sizeof(W1);
  memcpy(b1, in + o, sizeof(b1)); o += sizeof(b1);
  memcpy(W2, in + o, sizeof(W2)); o += sizeof(W2);
  memcpy(b2, in + o, sizeof(b2));
}
// ==== ML CORE END ===========================================================

// ============================================================================
// ADDESTRAMENTO LOCALE
// ============================================================================
void run_local_training(int epochs, float lr) {
  current_lr = lr;
  unsigned long start_time_ms = millis();

  for (int epoch = 1; epoch <= epochs; epoch++) {
    float epoch_loss = 0.0f;
    for (int n = 0; n < NUM_TRAIN_SAMPLES; n++) {
      epoch_loss += train_single_sample(train_images[n], train_labels[n]);
    }
    mqttClient.poll(); // mantiene viva la connessione (keep-alive) durante il training
    Serial.printf("[EPOCH %2d/%d] Loss Media Training: %.4f | Test Acc: %.2f%%\n",
                  epoch, epochs, epoch_loss / NUM_TRAIN_SAMPLES, evaluate_test_set());
  }

  unsigned long elapsed_time_ms = millis() - start_time_ms;
  Serial.println("-------------------------------------------------");
  Serial.printf("Tempo Totale Training OD (%d epoche x %d campioni): %lu ms (%.2f s)\n",
                epochs, NUM_TRAIN_SAMPLES, elapsed_time_ms, elapsed_time_ms / 1000.0f);
  Serial.printf("Tempo Medio per Epoca:      %.2f ms\n", (float)elapsed_time_ms / epochs);
  Serial.printf("Accuracy FINALE Test Set (sotto-rete p=%d%%): %.2f%%\n", P_PERCENT, evaluate_test_set());
  Serial.println("-------------------------------------------------");
}

// ============================================================================
// MQTT: INVIO / RICEZIONE
// ============================================================================
void send_weights_mqtt() {
  uint8_t* payload = (uint8_t*) malloc(OD_BYTE_SIZE);
  if (payload == NULL) {
    Serial.println("[MQTT Error] Allocazione RAM fallita per l'invio pesi!");
    return;
  }
  pack_submodel(payload);

  Serial.printf("[MQTT] Invio sotto-rete (%d byte) sul topic %s...\n", (int)OD_BYTE_SIZE, TOPIC_WEIGHTS);
  mqttClient.beginMessage(TOPIC_WEIGHTS, OD_BYTE_SIZE, false, 0, false);
  mqttClient.write(payload, OD_BYTE_SIZE);
  bool success = mqttClient.endMessage();

  Serial.println(success ? "[MQTT] Pesi inviati correttamente al server!"
                         : "[MQTT Error] Errore nell'invio del messaggio MQTT.");
  free(payload);
}

// Lettura robusta di n byte dallo stream del messaggio corrente
bool read_exact(uint8_t* dst, size_t n, uint32_t timeout_ms = 5000) {
  size_t got = 0;
  uint32_t t0 = millis();
  while (got < n) {
    int r = mqttClient.read(dst + got, n - got);
    if (r > 0) { got += r; t0 = millis(); }
    else {
      if (millis() - t0 > timeout_ms) return false;
      delay(1);
    }
  }
  return true;
}

void report_round_metrics(int train_samples, int epochs) {
  unsigned long long total_flops = flops_per_sample_od() * (unsigned long long)train_samples * (unsigned long long)epochs;
  double mflops = (double)total_flops / 1e6;

  size_t total_bytes = 2 * OD_BYTE_SIZE; // download sotto-rete + upload sotto-rete
  double total_mb = (double)total_bytes / (1024.0 * 1024.0);
  double full_mb  = (double)(2 * FULL_BYTE_SIZE) / (1024.0 * 1024.0);

  double energy_comp_j = (double)total_flops * JOULE_PER_FLOP;
  double energy_comm_j = total_mb * JOULE_PER_MB;
  double total_energy_j = energy_comp_j + energy_comm_j;

  Serial.println("\n========== METRICHE IOT ROUND (Ordered Dropout) ==========");
  Serial.printf("Profilo p=%d%% | neuroni nascosti attivi: %d/%d | parametri: %d\n",
                P_PERCENT, (int)HID_ACT, (int)HIDDEN_SIZE, (int)(N_W1 + HID_ACT + N_W2 + OUTPUT_SIZE));
  Serial.printf("Campioni Addestrati:     %d | Epoche: %d\n", train_samples, epochs);
  Serial.printf("Computazione Totale:      %.2f MFLOPs (%.2f GFLOPs)\n", mflops, mflops / 1000.0);
  Serial.printf("Banda Totale Scambiata:   %.4f MB (%zu byte) | rete completa: %.4f MB (-%.1f%%)\n",
                total_mb, total_bytes, full_mb, 100.0 * (1.0 - total_mb / full_mb));
  Serial.printf("Energia Totale Consumata: %.6f J (%.3f mJ)\n", total_energy_j, total_energy_j * 1e3);
  Serial.println("==========================================================\n");
}

// Il modello prunato ricevuto dal server è anche il segnale di inizio round:
// scarica -> addestra -> invia.
void onMqttMessage(int messageSize) {
  String topic = mqttClient.messageTopic();
  Serial.printf("\n[MQTT] Messaggio su %s (%d byte)\n", topic.c_str(), messageSize);

  if (topic != String(TOPIC_MODEL)) {
    while (mqttClient.available()) { mqttClient.read(); }
    return;
  }

  if (messageSize != (int)OD_BYTE_SIZE) {
    Serial.printf("[MQTT Error] Sotto-rete di dimensione errata! Attesi %d byte (p=%d%%), ricevuti %d. "
                  "Controlla che P_PERCENT coincida con il profilo in server_od.py\n",
                  (int)OD_BYTE_SIZE, P_PERCENT, messageSize);
    while (mqttClient.available()) { mqttClient.read(); }
    return;
  }

  uint8_t* payload = (uint8_t*) malloc(OD_BYTE_SIZE);
  if (payload == NULL) {
    Serial.println("[MQTT Error] Allocazione RAM fallita per la ricezione!");
    return;
  }
  if (!read_exact(payload, OD_BYTE_SIZE)) {
    Serial.println("[MQTT Error] Lettura incompleta della sotto-rete!");
    free(payload);
    return;
  }
  load_submodel(payload);
  free(payload);

  Serial.printf("\n=== RICEVUTA SOTTO-RETE (p=%d%%, %d neuroni nascosti): Avvio Round Locale OD ===\n",
                P_PERCENT, (int)HID_ACT);
  Serial.printf("[PRE-TRAINING] Accuracy sotto-rete globale: %.2f%%\n", evaluate_test_set());

  run_local_training(LOCAL_EPOCHS, LEARNING_RATE);
  Serial.println("=== Addestramento completato. Avvio invio pesi... ===");
  send_weights_mqtt();
  report_round_metrics(NUM_TRAIN_SAMPLES, LOCAL_EPOCHS);
}

void setup_wifi() {
  delay(10);
  Serial.printf("[WiFi] Connessione a %s ", WIFI_SSID);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  while (WiFi.status() != WL_CONNECTED) { delay(500); Serial.print("."); }
  Serial.printf("\n[WiFi] Connesso! IP: %s\n", WiFi.localIP().toString().c_str());
}

void reconnect_mqtt() {
  while (!mqttClient.connected()) {
    Serial.print("[MQTT] Connessione al broker MQTT...");
    char mqtt_device_id[48];
    snprintf(mqtt_device_id, sizeof(mqtt_device_id), "ESP32S3_OD_%s", CLIENT_ID);
    mqttClient.setId(mqtt_device_id);

    if (mqttClient.connect(MQTT_SERVER, MQTT_PORT)) {
      Serial.println(" Connesso!");
      mqttClient.subscribe(TOPIC_MODEL);
      Serial.printf("[MQTT] Sottoscritto al topic: %s\n", TOPIC_MODEL);
    } else {
      Serial.printf(" Fallito (errore=%d). Riprovo tra 5 secondi...\n", mqttClient.connectError());
      delay(5000);
    }
  }
}

// ============================================================================
// SETUP E LOOP PRINCIPALE
// ============================================================================
void setup() {
  Serial.begin(115200);
  while (!Serial) { delay(10); }
  delay(1000);

  Serial.println("\n=================================================");
  Serial.println("=== FL-OD: ESP32-S3 ORDERED DROPOUT TRAINING  ===");
  Serial.println("=================================================");
  Serial.printf("[CONFIG] %s | p=%d%% | sotto-rete 784-%d-10 | payload %d byte (rete completa: %d byte)\n",
                CLIENT_ID, P_PERCENT, (int)HID_ACT, (int)OD_BYTE_SIZE, (int)FULL_BYTE_SIZE);
  Serial.printf("[DATASET INFO] Training Samples: %d | Test Samples: %d\n", NUM_TRAIN_SAMPLES, NUM_TEST_SAMPLES);

  snprintf(TOPIC_MODEL,   sizeof(TOPIC_MODEL),   "fl_od/%s/model",   CLIENT_ID);
  snprintf(TOPIC_WEIGHTS, sizeof(TOPIC_WEIGHTS), "fl_od/%s/weights", CLIENT_ID);

  setup_wifi();
  mqttClient.onMessage(onMqttMessage);
  reconnect_mqtt();
}

void loop() {
  if (!mqttClient.connected()) reconnect_mqtt();
  mqttClient.poll();
}