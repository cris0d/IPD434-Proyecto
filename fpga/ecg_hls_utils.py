"""Funciones de apoyo para generar el IP de la CNN de ECG con hls4ml (IPD477).

Contiene todo lo que no es específico de una corrida: carga del modelo y los datos, creación del
proyecto hls4ml, métricas de verificación y lectura de reportes de síntesis.
"""
import os
import shutil
import contextlib
import io
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support,
                             ConfusionMatrixDisplay)

CLASS_NAMES = ["N", "S", "V", "F", "Q"]


@contextlib.contextmanager
def quiet():
    """Silencia los mensajes de hls4ml (p. ej. 'da4ml not installed')."""
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


# --------------------------------------------------------------------------------------------
# Herramientas
# --------------------------------------------------------------------------------------------
def setup_tools(vitis_binpath=None, vivado_binpath=None):
    """Agrega Vitis y Vivado al PATH (si se dan rutas) y muestra dónde quedó cada ejecutable.
    Devuelve True si vitis-run está disponible."""
    extra = [p for p in (vitis_binpath, vivado_binpath) if p]
    if extra:
        os.environ["PATH"] = ":".join(extra) + ":" + os.environ["PATH"]
    for exe in ("vitis-run", "vivado", "g++"):
        print(f"{exe:10s}", shutil.which(exe) or "NO ENCONTRADO")
    return shutil.which("vitis-run") is not None


# --------------------------------------------------------------------------------------------
# Modelo y datos
# --------------------------------------------------------------------------------------------
def logits_model(model):
    """Copia del modelo sin la softmax final: la clase (argmax) no cambia y se evita la exponencial."""
    from tensorflow import keras
    from tensorflow.keras import layers
    last = model.layers[-1]
    new = layers.Dense(last.units, activation=None, name="logits")
    lm = keras.Model(model.input, new(last.input))
    new.set_weights(last.get_weights())
    return lm


def fold_batchnorm(model):
    """Devuelve una copia del modelo con cada BatchNormalization absorbida en la Conv1D/Dense
    anterior (pesos y sesgo recalculados). En inferencia el resultado es idéntico, pero el
    hardware ya no necesita multiplicadores ni capas aparte para la normalización.
    Funciona con redes en cadena y con redes con ramas (residuales). Una BatchNorm solo se
    fusiona si la capa anterior es Conv1D/Dense y su salida va únicamente a esa BatchNorm.
    Los Dropout se eliminan (no hacen nada en inferencia)."""
    from collections import defaultdict
    from tensorflow import keras
    from tensorflow.keras import layers

    def as_list(t):
        return list(t) if isinstance(t, (list, tuple)) else [t]

    body = [l for l in model.layers if not isinstance(l, layers.InputLayer)]
    consumers = defaultdict(list)
    for l in body:
        for t in as_list(l.input):
            consumers[id(t)].append(l)

    new_inp = keras.Input(model.input_shape[1:])
    tmap = {id(model.input): new_inp}
    fused_bn, n_fold = set(), 0
    for l in body:
        ins = [tmap[id(t)] for t in as_list(l.input)]
        arg = ins if isinstance(l.input, (list, tuple)) else ins[0]
        if id(l) in fused_bn or isinstance(l, layers.Dropout):
            tmap[id(l.output)] = arg
            continue
        nxt = consumers[id(l.output)]
        if (isinstance(l, (layers.Conv1D, layers.Dense)) and not isinstance(l, layers.DepthwiseConv1D)
                and len(nxt) == 1 and isinstance(nxt[0], layers.BatchNormalization)):
            bn = nxt[0]
            w = l.get_weights()
            k = w[0]
            b = w[1] if l.use_bias else np.zeros(k.shape[-1], dtype=k.dtype)
            bw = dict(zip([v.name.split("/")[-1].split(":")[0] for v in bn.weights], bn.get_weights()))
            gamma = bw.get("gamma", np.ones_like(b))
            beta = bw.get("beta", np.zeros_like(b))
            scale = gamma / np.sqrt(bw["moving_variance"] + bn.epsilon)
            cfg = l.get_config()
            cfg["use_bias"] = True
            new = l.__class__.from_config(cfg)
            out = new(arg)
            new.set_weights([k * scale, (b - bw["moving_mean"]) * scale + beta])
            fused_bn.add(id(bn))
            n_fold += 1
        else:
            new = l.__class__.from_config(l.get_config())
            out = new(arg)
            if l.get_weights():
                new.set_weights(l.get_weights())
        tmap[id(l.output)] = out
    folded = keras.Model(new_inp, tmap[id(model.output)], name=model.name + "_bnfold")
    print(f"BatchNorm fusionadas: {n_fold}")
    return folded


def load_test_data(csv_path, input_len=94):
    """Lee el CSV de Kaggle (187 muestras + etiqueta) con el preprocesamiento del entrenamiento:
    si input_len = 94, rellena a 188 y promedia pares de muestras."""
    df = pd.read_csv(csv_path, header=None)
    X = df.iloc[:, :187].values.astype("float32")
    y = df.iloc[:, -1].astype(int).values
    if input_len == 94:
        X = np.pad(X, ((0, 0), (0, 1))).reshape(len(X), -1, 2).mean(axis=2)
    elif input_len != 187:
        raise ValueError("input_len debe ser 94 o 187")
    return np.ascontiguousarray(X[..., None]), y


def stratified_subset(y, n, seed):
    """Índices de un subconjunto estratificado de tamaño n."""
    idx, _ = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=seed)
    return np.sort(idx)


def save_tb_data(kmodel, X_tb, folder="tb_data"):
    """Guarda las entradas y los logits de Keras que hls4ml usa como testbench."""
    os.makedirs(folder, exist_ok=True)
    x_path, y_path = f"{folder}/x_tb.npy", f"{folder}/y_tb.npy"
    np.save(x_path, X_tb)
    np.save(y_path, kmodel.predict(X_tb, verbose=0))
    return x_path, y_path


# --------------------------------------------------------------------------------------------
# hls4ml
# --------------------------------------------------------------------------------------------
def create_hls4ml_model(model, prj_dir, project_name, W, Q, reuse_factor, strategy, io_type,
                        part, clk_period, tb_x, tb_y, trace=False):
    """Igual que create_hls4ml_model de la tesis, con io_stream y estrategia Resource.
    Con trace=True la configuración es por capa y se guarda la traza de cada una."""
    import hls4ml
    precision = f"fixed<{W},{Q},RND_CONV,SAT>"
    with quiet():
        if trace:
            config = hls4ml.utils.config_from_keras_model(model, granularity="name",
                                                          default_precision=precision, backend="Vitis")
            for layer in config["LayerName"]:
                config["LayerName"][layer]["Trace"] = True
        else:
            config = hls4ml.utils.config_from_keras_model(model, granularity="model",
                                                          default_precision=precision, backend="Vitis")
    config["Model"]["ReuseFactor"] = reuse_factor
    config["Model"]["Strategy"] = strategy

    if os.path.exists(prj_dir):
        shutil.rmtree(prj_dir)
    with quiet():
        hls_model = hls4ml.converters.convert_from_keras_model(
            model=model, hls_config=config, project_name=project_name, output_dir=prj_dir,
            input_data_tb=tb_x, output_data_tb=tb_y, part=part, clock_period=clk_period,
            io_type=io_type, backend="Vitis")
        hls_model.compile()
    return hls_model


def hls_predict(hls_model, X):
    """Logits del modelo de hls4ml (emulación en C++), con forma (n, clases)."""
    with quiet():
        out = hls_model.predict(np.ascontiguousarray(X))
    return np.asarray(out).reshape(len(X), -1)


# --------------------------------------------------------------------------------------------
# Métricas
# --------------------------------------------------------------------------------------------
def metrics(y_true, y_pred, class_names=CLASS_NAMES):
    """Accuracy, F1 macro y, por clase, sensibilidad (Se) y valor predictivo positivo (+P)."""
    k = range(len(class_names))
    p, r, _, _ = precision_recall_fscore_support(y_true, y_pred, labels=k, zero_division=0)
    out = {"acc": accuracy_score(y_true, y_pred),
           "f1_macro": f1_score(y_true, y_pred, average="macro", labels=k, zero_division=0)}
    out.update({f"Se_{c}": r[i] for i, c in enumerate(class_names)})
    out.update({f"+P_{c}": p[i] for i, c in enumerate(class_names)})
    return out


def compare_keras_hls(y_true, p_keras, p_hls, label_hls="hls4ml"):
    """Tabla con las métricas de Keras y de hls4ml lado a lado."""
    print(f"Misma clase que Keras en {100 * np.mean(p_hls == p_keras):.2f} % de {len(y_true)} latidos")
    return pd.DataFrame({"Keras (float)": metrics(y_true, p_keras),
                         label_hls: metrics(y_true, p_hls)}).round(4)


def plot_confusion(y_true, y_pred, title, class_names=CLASS_NAMES):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=class_names,
                                            labels=range(len(class_names)), normalize="true",
                                            values_format=".2f", cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(title)
    plt.tight_layout()
    plt.show()


# --------------------------------------------------------------------------------------------
# Reportes
# --------------------------------------------------------------------------------------------
def read_csynth(prj_dir, project_name, clk_period):
    """Recursos y latencia estimados por la síntesis HLS (csynth.xml)."""
    path = None
    for root, _, files in os.walk(prj_dir):
        if f"{project_name}_csynth.xml" in files:
            path = os.path.join(root, f"{project_name}_csynth.xml")
            break
    if path is None:
        print("No se encontró el reporte csynth.xml (¿se ejecutó la síntesis?)")
        return None
    root = ET.parse(path).getroot()
    res = {r.tag: r.text for r in root.find("AreaEstimates/Resources")}
    avail = {r.tag: r.text for r in root.find("AreaEstimates/AvailableResources")}
    lat = {e.tag: e.text for e in root.find("PerformanceEstimates/SummaryOfOverallLatency")}
    out = {}
    for k in ("LUT", "FF", "BRAM_18K", "DSP"):
        if k in res and str(res[k]).isdigit():
            out[k] = int(res[k])
            out[f"{k}_%"] = round(100 * int(res[k]) / max(1, int(avail.get(k, 1))), 2)
    cyc = lat.get("Worst-caseLatency") or lat.get("Best-caseLatency")
    if cyc and cyc.isdigit():
        out["latencia_ciclos"] = int(cyc)
        out["latencia_us"] = int(cyc) * clk_period / 1000
    out["intervalo_ciclos"] = lat.get("Interval-max")
    return out


def read_vivado_synth(prj_dir):
    """Utilización después de la síntesis lógica de Vivado (vivado_synth.rpt)."""
    path = os.path.join(prj_dir, "vivado_synth.rpt")
    if not os.path.exists(path):
        print("No se encontró vivado_synth.rpt (¿se ejecutó vsynth?)")
        return None
    out = {}
    lines = open(path).read().splitlines()
    for name, key in (("Slice LUTs", "LUT"), ("Slice Registers", "FF"),
                      ("Block RAM Tile", "BRAM_36K"), ("DSPs", "DSP")):
        for line in lines:
            if line.strip().startswith(f"| {name}"):
                cols = [c.strip() for c in line.split("|")[1:-1]]
                out[key] = float(cols[1])
                out[f"{key}_%"] = float(cols[-1])
                break
    return out
