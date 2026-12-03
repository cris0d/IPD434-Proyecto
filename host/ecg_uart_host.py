"""Prueba en hardware del IP ecg_cnn por UART (lado PC).

Envía latidos del test de MIT-BIH a la Zybo, recibe los logits calculados por el IP y compara
con las etiquetas (y, si se da --model, con el modelo de Keras en punto flotante).

Uso (con el env activado, desde la carpeta del proyecto):
    python ecg_uart_host.py --port /dev/ttyUSB1 --n 2000 --W 12 --Q 6 \
        --model modelos/b2_f8_k5_flatten_res__down2__seed42.keras

Por defecto usa el mismo subconjunto estratificado de 2000 latidos que la celda Verificar del
notebook (semilla 1), así los resultados se comparan directo con esa tabla.
"""
import argparse
import struct
import time

import numpy as np
import pandas as pd
import serial

import ecg_hls_utils as U

HDR_TX = b"\xA5\x5A"
HDR_RX = b"\x5A\xA5"


def quantize(x, W, Q):
    """Float -> código entero de ap_fixed<W,Q,AP_RND,AP_SAT> (mismo redondeo y saturación que el IP)."""
    F = W - Q
    q = np.floor(x * (1 << F) + 0.5).astype(np.int64)
    return np.clip(q, -(1 << (W - 1)), (1 << (W - 1)) - 1)


def dequantize(raw, W, Q):
    """Código crudo de W bits (leído en un carril de 16 bits) -> float, extendiendo el signo."""
    v = np.asarray(raw, dtype=np.int64) & ((1 << W) - 1)
    v = np.where(v & (1 << (W - 1)), v - (1 << W), v)
    return v / float(1 << (W - Q))


def read_exact(ser, n):
    buf = b""
    while len(buf) < n:
        chunk = ser.read(n - len(buf))
        if not chunk:
            raise TimeoutError(f"La placa no respondió (recibidos {len(buf)} de {n} bytes)")
        buf += chunk
    return buf


def wait_header(ser):
    prev = b""
    t_end = time.time() + 5
    while time.time() < t_end:
        b = ser.read(1)
        if not b:
            continue
        if prev + b == HDR_RX:
            return
        prev = b
    raise TimeoutError("No llegó la cabecera de respuesta (0x5A 0xA5)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyUSB1")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--csv", default="data/mitbih_test.csv")
    ap.add_argument("--input_len", type=int, default=94)
    ap.add_argument("--n", type=int, default=2000, help="latidos a probar (0 = test completo)")
    ap.add_argument("--seed", type=int, default=1, help="1 = mismo subconjunto que la celda Verificar")
    ap.add_argument("--W", type=int, default=12)
    ap.add_argument("--Q", type=int, default=6)
    ap.add_argument("--n_out", type=int, default=5)
    ap.add_argument("--cps", type=float, default=333_333_333.0,
                    help="cuentas por segundo del temporizador global (CPU/2; 333,33 MHz con CPU a 666,67 MHz)")
    ap.add_argument("--model", default=None, help="(opcional) .keras para comparar con Keras en float")
    ap.add_argument("--out", default="resultados_hw.npz")
    args = ap.parse_args()

    X, y = U.load_test_data(args.csv, args.input_len)
    idx = np.arange(len(y)) if args.n == 0 else U.stratified_subset(y, args.n, seed=args.seed)
    Xs, ys = X[idx], y[idx]
    codes = quantize(Xs[..., 0], args.W, args.Q)

    ser = serial.Serial(args.port, args.baud, timeout=2)
    time.sleep(0.5)
    banner = ser.read(ser.in_waiting or 1)
    if banner:
        print("Placa:", banner.decode(errors="replace").strip())
    ser.reset_input_buffer()

    rx_len = 2 * args.n_out + 3 * 4
    logits_raw = np.zeros((len(idx), args.n_out), dtype=np.int64)
    cycles = np.zeros((len(idx), 3), dtype=np.int64)
    t0 = time.time()
    for i, c in enumerate(codes):
        ser.write(HDR_TX + struct.pack(f"<{len(c)}h", *c.tolist()))
        wait_header(ser)
        data = read_exact(ser, rx_len)
        vals = struct.unpack(f"<{args.n_out}H3I", data)
        logits_raw[i] = vals[:args.n_out]
        cycles[i] = vals[args.n_out:]
        if (i + 1) % 200 == 0 or i + 1 == len(idx):
            print(f"  {i + 1}/{len(idx)} latidos | {time.time() - t0:.0f} s", flush=True)
    ser.close()

    logits_hw = dequantize(logits_raw, args.W, args.Q)
    p_hw = logits_hw.argmax(1)

    cols = {"FPGA (Zybo)": U.metrics(ys, p_hw)}
    if args.model:
        from tensorflow import keras
        p_keras = keras.models.load_model(args.model).predict(Xs, verbose=0).argmax(1)
        cols = {"Keras (float)": U.metrics(ys, p_keras), **cols}
        print(f"\nMisma clase que Keras (float): {100 * np.mean(p_hw == p_keras):.2f} % de {len(ys)} latidos")
    print(pd.DataFrame(cols).round(4).to_string())

    us = cycles / args.cps * 1e6
    print("\nTiempos por latido [µs] (mediana / máx):")
    for k, name in enumerate(["escritura x_in (AXI-Lite)", "cómputo del IP", "lectura y_out"]):
        print(f"  {name:28s} {np.median(us[:, k]):9.2f} / {us[:, k].max():9.2f}")
    print(f"  {'total':28s} {np.median(us.sum(1)):9.2f} / {us.sum(1).max():9.2f}")

    np.savez(args.out, idx=idx, y=ys, logits_hw=logits_hw, logits_raw=logits_raw, pred_hw=p_hw, cycles=cycles)
    print("\nGuardado en", args.out)
    U.plot_confusion(ys, p_hw, f"FPGA ap_fixed<{args.W},{args.Q}> (sensibilidad por clase)")


if __name__ == "__main__":
    main()
