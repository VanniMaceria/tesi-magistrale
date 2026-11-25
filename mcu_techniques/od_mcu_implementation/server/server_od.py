import time
import numpy as np
import paho.mqtt.client as mqtt
from torchvision import datasets
from net_od import (P_VALUES, hidden_width, submodel_byte_size, init_global_model, slice_model,
                    serialize_submodel, deserialize_submodel, aggregate_od, evaluate)

# ============================================================================
# CONFIGURAZIONE RETE E MQTT (Multi-Client)
# ============================================================================
MQTT_BROKER = "10.59.21.81"
MQTT_PORT = 1883

# Profilo Ordered Dropout fisso per ogni client. Deve coincidere con P_PERCENT dello sketch
# (p=0.25 -> P_PERCENT 25, ecc.). Come in task.py: p = [0.25, 0.5, 0.75, 1.0][id % 4].
CLIENT_PROFILES = {
    "client_0": 0.25,
    "client_1": 0.50,
}

# "holders": media dei soli client che possiedono il parametro | "flower": equivalente alla simulazione
AGG_MODE = "holders"
SEED = 42
ROUND_TIMEOUT_S = 900

received_client_weights = {}


def topic_model(cid):
    return f"fl_od/{cid}/model"


def topic_weights(cid):
    return f"fl_od/{cid}/weights"


def on_connect(client, userdata, flags, reason_code, properties):
    print(f"[Server] Connesso al broker MQTT con codice: {reason_code}")
    for cid in CLIENT_PROFILES:
        client.subscribe(topic_weights(cid))
        print(f"[Server] Sottoscrizione a: {topic_weights(cid)}")


def on_message(client, userdata, msg):
    parts = msg.topic.split("/")
    if len(parts) == 3 and parts[0] == "fl_od" and parts[2] == "weights" and parts[1] in CLIENT_PROFILES:
        cid = parts[1]
        expected = submodel_byte_size(CLIENT_PROFILES[cid])
        print(f"\n[MQTT] Ricevuta sotto-rete da '{cid}'! Dimensione: {len(msg.payload)} byte")
        if len(msg.payload) == expected:
            received_client_weights[cid] = msg.payload
        else:
            print(f"[ERRORE] Payload non valido per {cid} (p={CLIENT_PROFILES[cid]})! "
                  f"Attesi {expected}, ricevuti {len(msg.payload)}")


def load_test_set():
    """Stesso test set globale degli altri esperimenti: MNIST test, indici 2500-9999 (disgiunto dai client)."""
    mnist_test = datasets.MNIST(root='./data', train=False, download=True)
    X = mnist_test.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
    y = mnist_test.targets.numpy()
    return X[2500:], y[2500:]


def main():
    global received_client_weights

    max_p = max(CLIENT_PROFILES.values())
    if max_p < 1.0:
        print(f"[ATTENZIONE] Nessun client con p=1.0: i neuroni nascosti oltre {hidden_width(max_p)} "
              f"non verranno mai aggiornati e il profilo p=1.0 sarà degradato.")

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="FL_OD_Server_Coordinator")
    client.on_connect = on_connect
    client.on_message = on_message
    print(f"[Server] Connessione al broker MQTT {MQTT_BROKER}:{MQTT_PORT}...")
    client.connect(MQTT_BROKER, MQTT_PORT, 60)
    client.loop_start()

    print("[Server] Caricamento MNIST (Test Set globale: indici 2500-9999)...")
    X_test, y_test = load_test_set()
    print(f"[Server] Test Set = {len(X_test)} campioni")
    for cid, p in CLIENT_PROFILES.items():
        print(f"[Server] {cid}: p={p} -> {hidden_width(p)} neuroni nascosti, {submodel_byte_size(p)} B per direzione")

    global_model = init_global_model(SEED)

    try:
        while True:
            user_input = input("\n>>> Inserisci il numero di round globali (INVIO per default=1): ")
            total_rounds = int(user_input) if user_input.strip().isdigit() else 1

            for r in range(1, total_rounds + 1):
                print("\n==================================================")
                print(f"=== INIZIO ROUND FEDERATED OD {r}/{total_rounds} ===")
                print("==================================================")

                received_client_weights = {}

                # Il server taglia la sotto-rete di ciascun client; il client la scarica e addestra.
                # Messaggio NON retained: un retained rilancerebbe il training a ogni riconnessione.
                for cid, p in CLIENT_PROFILES.items():
                    payload = serialize_submodel(slice_model(global_model, p))
                    print(f"[MQTT] Invio sotto-rete a '{cid}' (p={p}, {len(payload)} byte) su {topic_model(cid)}...")
                    client.publish(topic_model(cid), payload)

                print(f"[Server] In attesa dei pesi da tutti i client ({list(CLIENT_PROFILES)})...")
                t0 = time.time()
                while len(received_client_weights) < len(CLIENT_PROFILES):
                    if time.time() - t0 > ROUND_TIMEOUT_S:
                        raise TimeoutError(f"Timeout round: ricevuti solo {list(received_client_weights)}")
                    time.sleep(0.5)

                print(f"[Server] Tutti i client hanno risposto. Aggregazione FedAvg OD (mode={AGG_MODE})...")
                updates = {}
                for cid, p in CLIENT_PROFILES.items():
                    updates[cid] = (p, deserialize_submodel(received_client_weights[cid], p))
                global_model = aggregate_od(global_model, updates, mode=AGG_MODE)

                accs = {p: evaluate(global_model, X_test, y_test, p) for p in P_VALUES}
                print("\n >>> [ACCURACY MODELLO GLOBALE (" + str(len(X_test)) + " campioni)] " +
                      " | ".join(f"p={p}: {a:.2f}%" for p, a in accs.items()) + " <<<\n")
                print(f"[Server] Round {r} completato.")

                if r < total_rounds:
                    time.sleep(3)

            print("\n>>> ESPERIMENTO FEDERATED ORDERED DROPOUT COMPLETATO! <<<")

    except KeyboardInterrupt:
        print("\n[Server] Chiusura in corso...")
    finally:
        client.loop_stop()
        client.disconnect()
        print("[Server] Disconnessione completata.")


if __name__ == "__main__":
    main()
