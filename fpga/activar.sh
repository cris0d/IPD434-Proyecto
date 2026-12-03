#!/usr/bin/env bash
# Activa el entorno de Python y las herramientas de AMD 2025.2.
# Uso (con source, no con bash):  source activar.sh
# Ajusta XILINX_DIR a tu instalación (la carpeta que contiene 2025.2/).
XILINX_DIR="${XILINX_DIR:-/tools/Xilinx}"
VER=2025.2
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "$_here/.venv/bin/activate"

# settings64.sh agrega vitis-run, v++ y vivado al PATH
for s in "$XILINX_DIR/$VER/Vitis/settings64.sh" "$XILINX_DIR/$VER/Vivado/settings64.sh" \
         "$XILINX_DIR/Vitis/$VER/settings64.sh" "$XILINX_DIR/Vivado/$VER/settings64.sh"; do
    [ -f "$s" ] && source "$s"
done

for exe in vitis-run vivado g++; do
    printf "%-10s %s\n" "$exe" "$(command -v $exe || echo 'NO ENCONTRADO: revisa XILINX_DIR')"
done
echo "Abre el notebook con:  jupyter lab"
