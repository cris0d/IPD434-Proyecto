#!/usr/bin/env bash
# Crea el entorno de Python para generar el IP de la CNN de ECG (se ejecuta una sola vez).
# Uso:  bash setup_env.sh
set -e
cd "$(dirname "$0")"

# 1) Paquetes del sistema: compilador C++ (hls_model.compile), graphviz (diagrama) y venv.
sudo apt update
sudo apt install -y build-essential graphviz python3-venv

# 2) Entorno virtual en ./.venv con Python 3.11, 3.12 o 3.13 (TensorFlow 2.21 no soporta 3.10)
PY=""
for v in python3.12 python3.11 python3.13; do command -v $v >/dev/null && { PY=$v; break; }; done
if [ -z "$PY" ]; then
    echo "No hay Python 3.11-3.13. En Ubuntu 22.04: sudo add-apt-repository ppa:deadsnakes/ppa && sudo apt install python3.12 python3.12-venv"
    exit 1
fi
echo "Usando $PY"
sudo apt install -y "${PY}-venv" || true
$PY -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3) Kernel de Jupyter con nombre propio (para elegirlo en el notebook)
python -m ipykernel install --user --name ipd477-hls4ml --display-name "Python (IPD477 hls4ml)"

# 4) Carpetas de trabajo
mkdir -p modelos data
python -c "import hls4ml, tensorflow as tf; print('hls4ml', hls4ml.__version__, '| tensorflow', tf.__version__)"
echo "Listo. Para trabajar: source activar.sh"
