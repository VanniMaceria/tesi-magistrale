"""
Crea un CSV per metrica (accuracy, loss, flops, banda, energia) a partire dai
server_aggregate.csv delle quattro tecniche.

Ogni CSV ha una riga per ripetizione (id_esperimento) e una colonna per tecnica (baseline, distillation, ordered_dropout, quantization);
il valore è quello dell'ULTIMO round di quella ripetizione.
"""
import argparse
import csv
import os
import re
from pathlib import Path


DEFAULT_BASE = Path(__file__).resolve().parent.parent / "simulation_results" / "FEMNIST" / "non-iid"

# nome della colonna nei CSV di output -> cartella con il server_aggregate.csv
TECHNIQUES = {
    "baseline": "baseline",
    "distillation": "distillation",
    "ordered_dropout": "ordered_dropout",
    "quantization": "quantization",
}

# nome del file di output -> colonna nel server_aggregate.csv
METRICS = {
    "accuracy": "accuracy",
    "loss": "loss",
    "flops": "flops_inferenza",
    "banda": "banda(MB)",
    "energia": "energia(J)",
}

INCLUDE_ID_COLUMN = True  # prima colonna "experiment_id" (id_esperimento) (mettere False per le sole 4 colonne)


def to_local_path(text):
    """Accetta anche percorsi Windows (C:\\...) quando lo script gira da WSL/Linux."""
    text = str(text)
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", text)
    if m and os.name != "nt":
        return Path("/mnt") / m.group(1).lower() / m.group(2).replace("\\", "/")
    return Path(text)


def read_last_round(path):
    """Restituisce {id_esperimento: riga dell'ultimo round}."""
    last = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            exp_id, rnd = int(row["id_esperimento"]), int(row["round"])
            if exp_id not in last or rnd > int(last[exp_id]["round"]):
                last[exp_id] = row
    return last


def fmt(value):
    return f"{float(value):.10g}"  # 'nan' resta 'nan'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=str(DEFAULT_BASE), help="cartella che contiene le 4 cartelle delle tecniche")
    parser.add_argument("--out", default=None, help="cartella di output (default: metriche_per_tecnica accanto allo script)")
    args = parser.parse_args()

    base = to_local_path(args.base)
    out_dir = to_local_path(args.out) if args.out else Path(__file__).resolve().parent / "metriche_per_tecnica"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Lettura: ultimo round di ogni ripetizione, per tecnica
    data = {}
    for name, folder in TECHNIQUES.items():
        path = base / folder / "server_aggregate.csv"
        if not path.is_file():
            raise FileNotFoundError(f"File non trovato per '{name}': {path}")
        data[name] = read_last_round(path)
        rounds = {int(r["round"]) for r in data[name].values()}
        print(f"[{name:16s}] {len(data[name])} ripetizioni, ultimo round: {sorted(rounds)}")

    ids = sorted(set().union(*(d.keys() for d in data.values())))
    for name, d in data.items():
        missing = [i for i in ids if i not in d]
        if missing:
            print(f"[ATTENZIONE] '{name}': mancano le ripetizioni {missing} (celle vuote nei CSV)")

    # 2. Un CSV per metrica
    print()
    for metric_file, column in METRICS.items():
        path = out_dir / f"{metric_file}.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow((["experiment_id"] if INCLUDE_ID_COLUMN else []) + list(TECHNIQUES))
            for i in ids:
                values = [fmt(data[n][i][column]) if i in data[n] else "" for n in TECHNIQUES]
                writer.writerow(([i] if INCLUDE_ID_COLUMN else []) + values)

        # Riepilogo e controllo: metriche senza variabilità o con NaN
        notes = []
        for n in TECHNIQUES:
            vals = [float(data[n][i][column]) for i in ids if i in data[n]]
            nans = sum(v != v for v in vals)
            clean = [v for v in vals if v == v]
            if nans:
                notes.append(f"{n}: {nans}/{len(vals)} NaN")
            elif len(set(clean)) == 1:
                notes.append(f"{n}: costante ({clean[0]:.4g})")
        print(f"-> {path.name:13s}" + (" | " + "; ".join(notes) if notes else ""))

    print(f"\nFile scritti in: {out_dir}")


if __name__ == "__main__":
    main()