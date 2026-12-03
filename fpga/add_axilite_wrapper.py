"""Envoltorio AXI-Lite para proyectos hls4ml con io_stream.

Basado en add_interface.py de la tesis (misma plantilla de pragmas): como Vitis HLS no permite
s_axilite sobre puertos hls::stream, la red generada por hls4ml se renombra a <proyecto>_core y se
agrega una función superior con el nombre original del proyecto, con puertos de arreglo en AXI-Lite
y la señal de interrupción. Así build_prj.tcl y vivado_synth.tcl no cambian: el top sigue siendo
<proyecto>. También reemplaza el testbench por uno que llama a la nueva función.
"""
import os
import re

PRAGMA_TEMPLATE = "    #pragma HLS INTERFACE mode={int_type} port={port} {args}\n"

WRAPPER_TEMPLATE = """
// ------------------------------------------------------------------------------------------
// Envoltorio AXI-Lite (agregado por add_axilite_wrapper.py)
// Recibe el latido completo como arreglo, lo pasa por stream a la red y devuelve los logits.
// ------------------------------------------------------------------------------------------
void {top}(
    input_t::value_type {in_port}[N_IN_TOTAL],
    result_t::value_type {out_port}[N_OUT_TOTAL]
) {{
{pragmas}
    hls::stream<input_t> in_s("in_s");
    #pragma HLS STREAM variable=in_s depth={in_steps}
    hls::stream<result_t> out_s("out_s");
    #pragma HLS STREAM variable=out_s depth={out_steps}

read_input:
    for (int t = 0; t < {in_steps}; t++) {{
        input_t v;
        for (int c = 0; c < input_t::size; c++) {{
            #pragma HLS UNROLL
            v[c] = {in_port}[t * input_t::size + c];
        }}
        in_s.write(v);
    }}

    {top}_core(in_s, out_s);

write_output:
    for (int t = 0; t < {out_steps}; t++) {{
        result_t r = out_s.read();
        for (int c = 0; c < result_t::size; c++) {{
            #pragma HLS UNROLL
            {out_port}[t * result_t::size + c] = r[c];
        }}
    }}
}}
"""

TESTBENCH_TEMPLATE = """#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "firmware/{top}.h"
#include "firmware/nnet_utils/nnet_helpers.h"

namespace nnet {{
bool trace_enabled = false;
std::map<std::string, void *> *trace_outputs = NULL;
size_t trace_type_size = sizeof(double);
}} // namespace nnet

// Testbench del envoltorio AXI-Lite: lee tb_data, llama a {top}() y compara con Keras.
int main() {{
    std::ifstream fin("tb_data/tb_input_features.dat");
    std::ifstream fpr("tb_data/tb_output_predictions.dat");
#ifdef RTL_SIM
    std::ofstream fout("tb_data/rtl_cosim_results.log");
#else
    std::ofstream fout("tb_data/csim_results.log");
#endif
    if (!fin.is_open() || !fpr.is_open()) {{
        std::cout << "ERROR: no se encontraron los archivos de tb_data" << std::endl;
        return 1;
    }}
    std::string iline, pline;
    int n = 0, same_class = 0;
    double max_err = 0;
    while (std::getline(fin, iline) && std::getline(fpr, pline)) {{
        std::istringstream is(iline), ps(pline);
        input_t::value_type x[N_IN_TOTAL];
        result_t::value_type y[N_OUT_TOTAL];
        float v;
        for (int i = 0; i < N_IN_TOTAL; i++) {{ is >> v; x[i] = v; }}
        std::vector<float> ref;
        while (ps >> v) ref.push_back(v);

        {top}(x, y);

        int am_hw = 0, am_ref = 0;
        for (int j = 0; j < N_OUT_TOTAL; j++) {{
            fout << (float)y[j] << " ";
            if ((float)y[j] > (float)y[am_hw]) am_hw = j;
            if (ref[j] > ref[am_ref]) am_ref = j;
            max_err = std::fmax(max_err, std::fabs((float)y[j] - ref[j]));
        }}
        fout << std::endl;
        same_class += (am_hw == am_ref);
        n++;
    }}
    std::cout << "Latidos: " << n << " | misma clase que Keras: " << same_class
              << " | error maximo en logits: " << max_err << std::endl;
    return 0;
}}
"""


def add_axilite_wrapper(prj_dir, project_name, n_in, n_out, in_steps, out_steps=1,
                        in_port="x_in", out_port="y_out", interrupt=True):
    """Modifica el proyecto hls4ml en prj_dir. Ejecútalo DESPUÉS de hls_model.compile()/predict()
    y ANTES de hls_model.build(): compile() vuelve a escribir el proyecto y borraría estos cambios."""
    fw = os.path.join(prj_dir, "firmware")
    cpp, hdr = os.path.join(fw, f"{project_name}.cpp"), os.path.join(fw, f"{project_name}.h")
    tb = os.path.join(prj_dir, f"{project_name}_test.cpp")

    with open(cpp, encoding="UTF8") as f:
        src = f.read()
    if f"{project_name}_core(" in src:
        print("El envoltorio ya estaba agregado; no se modifica nada.")
        return
    # 1) Renombrar la red a <proyecto>_core y quitar su pragma de interfaz (como hace add_interface)
    src = re.sub(rf"\bvoid\s+{project_name}\s*\(", f"void {project_name}_core(", src, count=1)
    src = "".join(l for l in src.splitlines(keepends=True)
                  if not (("#pragma" in l.lower()) and ("interface" in l.lower())))
    # 2) Agregar la función superior con AXI-Lite (misma plantilla que add_interface)
    pragmas = "".join(PRAGMA_TEMPLATE.format(int_type="s_axilite", port=p, args="") for p in (in_port, out_port))
    if interrupt:
        pragmas += PRAGMA_TEMPLATE.format(int_type="s_axilite", port="return", args="")
    src += WRAPPER_TEMPLATE.format(top=project_name, in_port=in_port, out_port=out_port,
                                   pragmas=pragmas.rstrip("\n"), in_steps=in_steps, out_steps=out_steps)
    with open(cpp, "w", encoding="UTF8") as f:
        f.write(src)

    # 3) Cabecera: prototipos de la red (core) y del nuevo top
    with open(hdr, encoding="UTF8") as f:
        h = f.read()
    h = re.sub(rf"\bvoid\s+{project_name}\s*\(", f"void {project_name}_core(", h, count=1)
    proto = (f"\n#define N_IN_TOTAL {n_in}\n#define N_OUT_TOTAL {n_out}\n\n"
             f"// Top con interfaz AXI-Lite\nvoid {project_name}(\n"
             f"    input_t::value_type {in_port}[N_IN_TOTAL],\n"
             f"    result_t::value_type {out_port}[N_OUT_TOTAL]\n);\n")
    guard_end = h.rfind("#endif")
    h = h[:guard_end] + proto + "\n" + h[guard_end:]
    with open(hdr, "w", encoding="UTF8") as f:
        f.write(h)

    # 4) Testbench nuevo (el de hls4ml llama a la función con streams)
    with open(tb, "w", encoding="UTF8") as f:
        f.write(TESTBENCH_TEMPLATE.format(top=project_name))
    print(f"Envoltorio AXI-Lite agregado: top = {project_name}(), red = {project_name}_core(), "
          f"entrada {n_in} valores, salida {n_out} valores, interrupción = {interrupt}")
