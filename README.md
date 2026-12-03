# Clasificación de latidos de ECG en una FPGA con hls4ml

Proyecto de los cursos IPD434 (Seminario de Soft Computing) e IPD477 (Bioingeniería Electrónica), UTFSM.
Extiende el artículo de Inadagbo et al., *"Exploiting FPGA Capabilities for Accelerated Biomedical Computing"* (IEEE SPA 2023):

1. **Réplica** de las redes del artículo (LSTM, CNN, Bi-LSTM, DBN) y de su ResNet-20.
2. **Barrido de 144 CNN 1-D** para encontrar la mejor red que cabe en una FPGA pequeña.
3. **Cuantización** a punto fijo emulada con hls4ml.
4. **Implementación** en una **Zybo Z7-10 (Zynq-7000 XC7Z010)** con hls4ml, Vitis HLS, Vivado y Vitis, y prueba en la placa con los 21.892 latidos de test.

Red implementada: `b2_f8_k5_flatten_res` (2 bloques residuales, 8 filtros, kernel 5, cabeza Flatten), entrada de 94 muestras, `ap_fixed<12,6>`.

| Métrica (test completo, 21.892 latidos) | Keras (float32) | FPGA (12 bits) |
|---|---|---|
| Accuracy | 98,16 % | 98,10 % |
| F1 macro | 0,900 | 0,898 |
| Misma clase que en software | — | 99,63 % |
| Latencia de cómputo del IP | — | 672 µs (50 MHz) |
| Recursos (XC7Z010) | — | 12.605 LUT · 36 BRAM36 · 14 DSP |
| Potencia del acelerador (estimada por Vivado) | — | 73 mW |

> **Limitación:** la evaluación usa el split de Kaggle (Kachuee et al.), que es **intra-paciente**: latidos de un mismo paciente aparecen en entrenamiento y test. La evaluación inter-paciente (DS1/DS2, de Chazal et al.) queda como trabajo futuro.

---

## Estructura

```
├── notebooks/                          # Software, en Google Colab (GPU T4)
│   ├── 01_replica_paper/               # réplica de las 4 redes del artículo
│   │   ├── LSTM_replica_paper_ECG.ipynb
│   │   ├── CNN_replica_paper_ECG.ipynb
│   │   ├── BiLSTM_replica_paper_ECG.ipynb
│   │   └── DBN_replica_paper_ECG.ipynb
│   ├── 02_CNN_barrido_FPGA.ipynb       # barrido de 144 CNN 1-D
│   ├── 03_CNN_candidatas_cuantizacion.ipynb  # candidatas con 3 semillas + cuantización → MODELO FINAL
│   └── 04_ResNet_replica_vs_CNN.ipynb  # ResNet-20 del artículo vs. la CNN final
├── fpga/                               # Generación del IP (Linux local, AMD 2025.2)
│   ├── crear_ip_ecg_cnn.ipynb          # Keras → hls4ml → Vitis HLS → IP con AXI-Lite
│   ├── ecg_hls_utils.py                # datos, fusión de BatchNorm, conversión, métricas
│   ├── add_axilite_wrapper.py          # envoltorio AXI-Lite + interrupción
│   ├── requirements.txt
│   ├── setup_env.sh                    # crea .venv (una vez)
│   └── activar.sh                      # activa .venv y las herramientas de AMD
├── vitis/
│   └── ecg_cnn_test.c                  # programa bare-metal del ARM
├── host/
│   └── ecg_uart_host.py                # envía latidos por UART y calcula métricas
└── docs/                               # informe final y figuras TikZ
```

Todos los notebooks se entregan **ejecutados**, con sus salidas, para documentar los resultados.

---

## 1. Datos

Dataset de Kaggle **"ECG Heartbeat Categorization"** (`shayanfazeli/heartbeat`): `mitbih_train.csv` (87.554 latidos) y `mitbih_test.csv` (21.892 latidos). Cada latido son 187 muestras a 125 Hz, normalizadas a [0, 1].

Los notebooks de Colab lo descargan solos con `kagglehub`. Para la parte FPGA, copia `mitbih_test.csv` a `fpga/data/`.

---

## 2. Software: réplica y diseño de la red (Google Colab)

Activa la GPU T4 (`Entorno de ejecución → Cambiar tipo de entorno`). Los notebooks 02–04 guardan todo en Google Drive y se retoman si Colab se desconecta.

| Notebook | Qué hace | Resultados en Drive |
|---|---|---|
| `01_replica_paper/*` | Reconstruye cada red del artículo por su número de parámetros, la entrena hasta converger y la compara con la Tabla II del artículo | descarga `resultados_<red>.zip` |
| `02_CNN_barrido_FPGA` | Entrena 144 CNN 1-D variando bloques (1–4), filtros (8/16/32), kernel (3/5/7), cabeza (GAP/Flatten), residual (sí/no) y entrada (187/94). Arma el frente de Pareto F1 vs. costo | `MyDrive/IPD477_cnn_sweep/` (CSV) |
| `03_CNN_candidatas_cuantizacion` | Reentrena las 4 candidatas con 3 semillas, elige entrada 187 o 94 y emula la cuantización `ap_fixed<W,I>` con hls4ml | `MyDrive/IPD477_candidatas/` |
| `04_ResNet_replica_vs_CNN` | Replica la ResNet-20 2-D del artículo y otras redes de la literatura, y las compara en F1, parámetros y MAC | `MyDrive/IPD477_resnet/` |

### Cómo se obtiene la red que se implementa

La red final se entrena en **`03_CNN_candidatas_cuantizacion.ipynb`**:

1. En la celda de configuración, la candidata `b2_f8_k5_flatten_res` está definida como `dict(n_blocks=2, filters=8, kernel=5, head="flatten", residual=True)`, con `SEEDS = [42, 7, 123]` y `DOWNS = [1, 2]` (1 = 187 muestras, 2 = 94 muestras).
2. Al ejecutar el entrenamiento, cada modelo se guarda en Drive como:
   ```
   MyDrive/IPD477_candidatas/modelos/<candidata>__down<1|2>__seed<semilla>.keras
   ```
3. El modelo implementado es **`b2_f8_k5_flatten_res__down2__seed42.keras`**: 2 bloques residuales, entrada de 94 muestras, semilla 42. Descárgalo de Drive y cópialo a `fpga/modelos/`.

> En la versión guardada, la emulación de cuantización usa `WIDTHS = [16, 12]`. Para reproducir la curva completa de la presentación (16, 12, 10, 8 y 6 bits), cambia a `WIDTHS = [16, 12, 10, 8, 6]`.

---

## 3. Generación del IP con hls4ml (Linux local)

Requisitos: Ubuntu, Python 3.11–3.13, `g++` y **AMD Vitis/Vivado 2025.2** (hls4ml 1.3 usa `vitis-run`, que no existe en Vitis HLS 2022.2).

```bash
cd fpga
bash setup_env.sh                 # una sola vez: crea .venv e instala requirements.txt
export XILINX_DIR=/ruta/a/Xilinx  # carpeta que contiene 2025.2/
source activar.sh                 # activa .venv y agrega vitis-run y vivado al PATH
mkdir -p modelos data             # copia aquí el .keras y mitbih_test.csv
jupyter lab                       # abre crear_ip_ecg_cnn.ipynb, kernel "Python (IPD477 hls4ml)"
```

El notebook hace, en orden:

1. **Carga el modelo** y fusiona las BatchNorm en las convoluciones (`fold_bn = True`). Quita la softmax: el IP entrega los 5 logits y la clase es el argmax.
2. **Crea el proyecto hls4ml** con `ap_fixed<12,6>`, `reuse_factor = 1024` (hls4ml lo ajusta a 320 en las convoluciones), `strategy = "Resource"` e `io_type = "io_stream"`, para la parte `xc7z010clg400-1`.
3. **Verifica** la emulación en C++ contra Keras: accuracy, F1, Se y +P por clase.
4. **Agrega el envoltorio AXI-Lite** (`add_axilite_wrapper.py`). Vitis HLS no acepta `s_axilite` sobre `hls::stream`, así que la red queda como `ecg_cnn_core` y el top `ecg_cnn` expone dos arreglos AXI-Lite, `x_in[94]` y `y_out[5]`, más una interrupción.
5. **Ejecuta el backend**: simulación en C, síntesis HLS, exportación del IP y síntesis en Vivado. La cosimulación queda desactivada porque es muy lenta para esta red.

Si el PC se queda sin RAM durante la síntesis, córrela desde la terminal con memoria limitada, en la carpeta del proyecto hls4ml:

```bash
cd hls4ml_prj/ecg_cnn_W12Q6_xc7z010clg400_15ns_R1024
systemd-run --user --scope -p MemoryMax=9G -p MemorySwapMax=3G nice -n 19 \
  vitis-run --mode hls --tcl build_prj.tcl 2>&1 | tee synth.log
```

### Dónde queda el IP

```
fpga/hls4ml_prj/ecg_cnn_W12Q6_xc7z010clg400_15ns_R1024/
└── ecg_cnn_prj/solution1/impl/
    ├── ip/            ← repositorio de IP para Vivado (component.xml + drivers)
    └── export.zip     ← el mismo IP comprimido
```

La carpeta **`impl/ip/`** es la que se agrega en Vivado. También trae los drivers en C del IP (`xecg_cnn.h`, `xecg_cnn.c`), que Vitis incluye solo al crear la plataforma.

---

## 4. Vivado: block design

1. **Crear el proyecto** RTL para la Zybo Z7-10. Elige la placa en *Boards* (requiere los board files de Digilent) o la parte `xc7z010clg400-1`.
2. **Agregar el IP al catálogo:** `Settings → IP → Repository → +` y selecciona la carpeta `.../solution1/impl/ip`. Debe aparecer `ecg_cnn`.
3. **Create Block Design** y agrega:
   - **ZYNQ7 Processing System**, y luego *Run Block Automation*, que aplica el preset de la placa con DDR y MIO.
   - Doble clic en el ZYNQ7 para configurarlo:
     - *Clock Configuration → PL Fabric Clocks → FCLK_CLK0 = 50 MHz*.
     - *Interrupts → Fabric Interrupts → PL-PS Interrupt Ports → IRQ_F2P* (habilitado).
     - *PS-PL Configuration → AXI GP0 Master* (habilitado por defecto).
   - El IP **`ecg_cnn`**.
4. **Run Connection Automation:** conecta `s_axi_control` del IP al `M_AXI_GP0` a través de un *AXI Interconnect / SmartConnect* y agrega un *Processor System Reset*. Revisa que los resets del interconnect queden en `interconnect_aresetn` y los del IP en `peripheral_aresetn`.
5. **Interrupción:** conecta la salida `interrupt` de `ecg_cnn` a `IRQ_F2P[0:0]` del ZYNQ7.
6. **Validate Design** (F6). En *Address Editor* debe aparecer el rango asignado a `ecg_cnn`.
7. En *Sources*, clic derecho sobre el block design:
   - **Generate Output Products**.
   - **Create HDL Wrapper** (*Let Vivado manage*). El wrapper debe quedar como **top**.
8. **Generate Bitstream**: corre síntesis e implementación.
9. **File → Export → Export Hardware**, marcando *Include bitstream*. Se genera `design_1_wrapper.xsa`.

---

## 5. Vitis 2025.2: programa del ARM

En el IDE unificado de Vitis 2025.2:

1. **Plataforma:** *File → New Component → Platform*. Selecciona el `design_1_wrapper.xsa`, sistema operativo *standalone* y procesador `ps7_cortexa9_0`. Compila la plataforma (*Build*).
2. **Aplicación:** *File → New Component → Application*. Elige la plataforma anterior y la plantilla *Empty Application (C)*. Copia `vitis/ecg_cnn_test.c` a `src/` y compila.
3. **Ejecutar en la placa:** conecta la Zybo por USB (JTAG + UART) y lanza *Run*. Si aparece `invalid command name "ps7_init"`, edita `launch.json`:
   - *Initialization file* → `<plataforma>/hw/sdt/ps7_init.tcl`
   - *Bitstream file* → `<plataforma>/hw/sdt/design_1_wrapper.bit`

El programa:
- recibe cada latido por UART;
- empaqueta 2 valores de 16 bits por palabra y escribe `x_in`;
- da `start` y espera la interrupción (`USE_INTERRUPT 1`);
- lee los 5 logits;
- mide los ciclos con el *global timer* del Cortex-A9 (333,33 MHz);
- responde al PC.

**Protocolo UART** (115.200 baud):
- PC → placa: `0xA5 0x5A` + 94 × int16.
- Placa → PC: `0x5A 0xA5` + 5 × uint16 (logits) + 3 × uint32 (ciclos de escritura, cómputo y lectura).

---

## 6. Prueba en la placa (PC)

Con la aplicación corriendo en la Zybo y la terminal serie cerrada:

```bash
pip install pyserial
cd host
python ecg_uart_host.py --port /dev/ttyUSB1 --csv ../fpga/data/mitbih_test.csv --n 0 \
  --model ../fpga/modelos/b2_f8_k5_flatten_res__down2__seed42.keras --out resultados_hw.npz
```

`--n 0` corre el test completo (21.892 latidos). El script:
- submuestrea y cuantiza cada latido (×64 → int16);
- lo envía a la placa;
- compara la clase predicha con Keras;
- imprime accuracy, F1, Se/+P por clase y la latencia;
- guarda logits y ciclos en el `.npz`.

---

## Referencias

- S. Inadagbo, H. Arig, B. Alici, O. Isik, "Exploiting FPGA Capabilities for Accelerated Biomedical Computing", IEEE SPA 2023.
- M. Kachuee, S. Fazeli, M. Sarrafzadeh, "ECG Heartbeat Classification: A Deep Transferable Representation", IEEE ICHI 2018.
- J. Duarte et al., "Fast inference of deep neural networks in FPGAs for particle physics", JINST 13 P07027, 2018 (hls4ml).
