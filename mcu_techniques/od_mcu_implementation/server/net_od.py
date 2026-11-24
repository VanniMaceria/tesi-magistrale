import numpy as np

# ============================================================================
# CONFIGURAZIONE ARCHITETTURA (deve coincidere con model_weights.h dello sketch)
# Rete globale (p=1): 784 -> 32 -> 10. L'Ordered Dropout riduce solo lo strato nascosto.
# Convenzione dei pesi = layout C++ dello sketch: W1[784][32], W2[32][10].
# ============================================================================
INPUT_SIZE = 784
HIDDEN_SIZE = 32
OUTPUT_SIZE = 10
P_VALUES = [0.25, 0.5, 0.75, 1.0]
FLOAT_BYTES = np.dtype(np.float32).itemsize  # 4


def hidden_width(p):
    """Neuroni nascosti attivi per il profilo p (stessa regola di task.py: max(1, int(H*p)))."""
    return max(1, int(HIDDEN_SIZE * p + 1e-9))


def submodel_param_count(p):
    h = hidden_width(p)
    return INPUT_SIZE * h + h + h * OUTPUT_SIZE + OUTPUT_SIZE


def submodel_byte_size(p):
    return submodel_param_count(p) * FLOAT_BYTES


# ============================================================================
# MODELLO GLOBALE
# ============================================================================
def init_global_model(seed=42):
    """Init uniforme come nn.Linear di PyTorch: U(-1/sqrt(fan_in), 1/sqrt(fan_in))."""
    rng = np.random.default_rng(seed)
    b_in = 1.0 / np.sqrt(INPUT_SIZE)
    b_hid = 1.0 / np.sqrt(HIDDEN_SIZE)
    return {
        "W1": rng.uniform(-b_in, b_in, (INPUT_SIZE, HIDDEN_SIZE)).astype(np.float32),
        "b1": rng.uniform(-b_in, b_in, HIDDEN_SIZE).astype(np.float32),
        "W2": rng.uniform(-b_hid, b_hid, (HIDDEN_SIZE, OUTPUT_SIZE)).astype(np.float32),
        "b2": rng.uniform(-b_hid, b_hid, OUTPUT_SIZE).astype(np.float32),
    }


# ============================================================================
# SLICING (lato server) E SERIALIZZAZIONE
# Payload float32 little-endian: W1[:, :h] (784 x h) | b1[:h] | W2[:h, :] (h x 10) | b2
# ============================================================================
def slice_model(model, p):
    h = hidden_width(p)
    return {
        "W1": model["W1"][:, :h].copy(),
        "b1": model["b1"][:h].copy(),
        "W2": model["W2"][:h, :].copy(),
        "b2": model["b2"].copy(),
    }


def serialize_submodel(sub):
    return b"".join(np.ascontiguousarray(sub[k], dtype="<f4").tobytes() for k in ("W1", "b1", "W2", "b2"))


def deserialize_submodel(payload, p):
    h = hidden_width(p)
    expected = submodel_byte_size(p)
    if len(payload) != expected:
        raise ValueError(f"payload {len(payload)} B != {expected} B attesi per p={p}")
    flat = np.frombuffer(payload, dtype="<f4")
    o = 0
    W1 = flat[o:o + INPUT_SIZE * h].reshape(INPUT_SIZE, h); o += INPUT_SIZE * h
    b1 = flat[o:o + h]; o += h
    W2 = flat[o:o + h * OUTPUT_SIZE].reshape(h, OUTPUT_SIZE); o += h * OUTPUT_SIZE
    b2 = flat[o:o + OUTPUT_SIZE]
    return {"W1": W1.copy(), "b1": b1.copy(), "W2": W2.copy(), "b2": b2.copy()}


# ============================================================================
# AGGREGAZIONE FEDAVG ORDERED-DROPOUT-AWARE
# Ogni client restituisce solo la sua sotto-rete (angolo in alto a sinistra).
#   mode="holders": ogni parametro è la media pesata dei SOLI client che lo possiedono;
#                   se nessun client lo possiede, resta il valore globale precedente.
#   mode="flower":  equivalente alla simulazione Flower: nel FedAvg classico i client che
#                   non possiedono un parametro lo restituiscono invariato (= valore globale),
#                   che quindi entra nella media con il peso di quel client.
# ============================================================================
def aggregate_od(global_model, client_updates, n_samples=None, mode="holders"):
    """client_updates: {cid: (p, sub_model)}  ->  nuovo modello globale"""
    ids = list(client_updates.keys())
    if n_samples is None:
        w = {c: 1.0 / len(ids) for c in ids}
    else:
        tot = float(sum(n_samples[c] for c in ids))
        w = {c: n_samples[c] / tot for c in ids}

    acc = {k: np.zeros_like(v, dtype=np.float64) for k, v in global_model.items()}
    wsum = {k: np.zeros_like(v, dtype=np.float64) for k, v in global_model.items()}

    for cid, (p, sub) in client_updates.items():
        h = hidden_width(p)
        wc = w[cid]
        acc["W1"][:, :h] += wc * sub["W1"];  wsum["W1"][:, :h] += wc
        acc["b1"][:h] += wc * sub["b1"];     wsum["b1"][:h] += wc
        acc["W2"][:h, :] += wc * sub["W2"];  wsum["W2"][:h, :] += wc
        acc["b2"] += wc * sub["b2"];         wsum["b2"] += wc

    new = {}
    for k, old in global_model.items():
        if mode == "holders":
            new[k] = np.where(wsum[k] > 0, acc[k] / np.maximum(wsum[k], 1e-12), old)
        elif mode == "flower":
            new[k] = acc[k] + (1.0 - wsum[k]) * old
        else:
            raise ValueError(f"mode sconosciuta: {mode}")
        new[k] = new[k].astype(np.float32)
    return new


# ============================================================================
# VALUTAZIONE (forward della sotto-rete di profilo p sul modello globale)
# ============================================================================
def forward(model, X, p=1.0):
    h = hidden_width(p)
    z = X @ model["W1"][:, :h] + model["b1"][:h]
    a = np.maximum(z, 0.0)
    return a @ model["W2"][:h, :] + model["b2"]


def evaluate(model, X, y, p=1.0):
    pred = forward(model, X, p).argmax(axis=1)
    return 100.0 * float((pred == y).mean())
