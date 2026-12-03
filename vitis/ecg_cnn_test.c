/*
 * Prueba del IP ecg_cnn (hls4ml) en la Zybo Z7-10 a través del UART.
 *
 * Protocolo (binario, 115200 8N1):
 *   PC -> placa : 0xA5 0x5A + 94 valores int16 little-endian (latido ya cuantizado a ap_fixed<W,Q>)
 *   placa -> PC : 0x5A 0xA5 + 5 valores int16 (logits crudos, sin extender signo)
 *                 + 3 valores uint32: ciclos de escritura, de cómputo y de lectura
 *                   (contador global del Cortex-A9, COUNTS_PER_SECOND = CPU/2)
 *
 * La conversión a punto fijo y la interpretación de los logits se hacen en el PC (ecg_uart_host.py),
 * así este programa no depende de W y Q.
 */
#include <stdint.h>
#include <stddef.h>
#include "xparameters.h"
#include "xil_printf.h"
#include "xil_io.h"
#include "xil_cache.h"
#include "xecg_cnn.h"

extern char inbyte(void);
extern void outbyte(char c);

/* 1 = esperar el fin del cómputo con la interrupción (IRQ_F2P[0]); 0 = consultar ap_done (polling) */
#define USE_INTERRUPT 1

#define N_IN   XECG_CNN_CONTROL_DEPTH_X_IN    /* 94 */
#define N_OUT  XECG_CNN_CONTROL_DEPTH_Y_OUT   /* 5  */

/* Bytes por elemento en los registros AXI-Lite: HLS rellena a 8, 16 o 32 bits */
#define LANE_BYTES(w)  ((w) <= 8 ? 1 : ((w) <= 16 ? 2 : 4))
#define IN_LANE   LANE_BYTES(XECG_CNN_CONTROL_WIDTH_X_IN)
#define OUT_LANE  LANE_BYTES(XECG_CNN_CONTROL_WIDTH_Y_OUT)

/* Temporizador global del Cortex-A9 (corre a CPU/2). Se lee directo de sus registros, así no
 * depende de xtime_l.h, que no viene en todas las BSP de Vitis 2025.x. */
#define GT_BASE      0xF8F00200U
#define GT_COUNT_LO  (GT_BASE + 0x00)
#define GT_COUNT_HI  (GT_BASE + 0x04)
#define GT_CONTROL   (GT_BASE + 0x08)

static void gt_enable(void)
{
    Xil_Out32(GT_CONTROL, Xil_In32(GT_CONTROL) | 0x1);
}

static uint64_t gt_now(void)
{
    uint32_t hi, lo, hi2;
    do {
        hi  = Xil_In32(GT_COUNT_HI);
        lo  = Xil_In32(GT_COUNT_LO);
        hi2 = Xil_In32(GT_COUNT_HI);
    } while (hi != hi2);
    return ((uint64_t)hi << 32) | lo;
}

static XEcg_cnn ip;
static volatile int ip_done = 0;

#if USE_INTERRUPT
#include "xscugic.h"
#include "xil_exception.h"
#define ECG_IRQ_ID 61          /* IRQ_F2P[0] en el Zynq-7000 */
static XScuGic gic;

static void ecg_isr(void *ref)
{
    XEcg_cnn *p = (XEcg_cnn *)ref;
    XEcg_cnn_InterruptClear(p, 1);   /* bit 0 = ap_done */
    ip_done = 1;
}

static int setup_interrupt(void)
{
    XScuGic_Config *cfg;
#ifdef SDT
    cfg = XScuGic_LookupConfig(XPAR_XSCUGIC_0_BASEADDR);
#else
    cfg = XScuGic_LookupConfig(XPAR_SCUGIC_SINGLE_DEVICE_ID);
#endif
    if (cfg == NULL) return XST_FAILURE;
    if (XScuGic_CfgInitialize(&gic, cfg, cfg->CpuBaseAddress) != XST_SUCCESS) return XST_FAILURE;

    Xil_ExceptionInit();
    Xil_ExceptionRegisterHandler(XIL_EXCEPTION_ID_INT, (Xil_ExceptionHandler)XScuGic_InterruptHandler, &gic);
    if (XScuGic_Connect(&gic, ECG_IRQ_ID, (Xil_InterruptHandler)ecg_isr, &ip) != XST_SUCCESS) return XST_FAILURE;
    XScuGic_SetPriorityTriggerType(&gic, ECG_IRQ_ID, 0xA0, 0x3);   /* flanco de subida */
    XScuGic_Enable(&gic, ECG_IRQ_ID);
    Xil_ExceptionEnable();

    XEcg_cnn_InterruptEnable(&ip, 1);
    XEcg_cnn_InterruptGlobalEnable(&ip);
    return XST_SUCCESS;
}
#endif

/* ---- UART (stdin/stdout de la BSP) ---- */
static uint8_t rx_byte(void) { return (uint8_t)inbyte(); }
static void tx_byte(uint8_t b) { outbyte((char)b); }
static void tx_u16(uint16_t v) { tx_byte(v & 0xFF); tx_byte(v >> 8); }
static void tx_u32(uint32_t v) { tx_u16(v & 0xFFFF); tx_u16(v >> 16); }

static void wait_header(void)
{
    uint8_t prev = 0, cur;
    for (;;) {
        cur = rx_byte();
        if (prev == 0xA5 && cur == 0x5A) return;
        prev = cur;
    }
}

/* Empaqueta elementos de 'lane' bytes en palabras de 32 bits (little-endian, como el bus AXI) */
static void pack_words(const uint16_t *v, int n, int lane, u32 *words, int *n_words)
{
    int per_word = 4 / lane, w = 0;
    for (int i = 0; i < n; i += per_word, w++) {
        u32 acc = 0;
        for (int k = 0; k < per_word && i + k < n; k++) {
            u32 mask = (lane == 4) ? 0xFFFFFFFFu : ((1u << (8 * lane)) - 1u);
            acc |= ((u32)v[i + k] & mask) << (8 * lane * k);
        }
        words[w] = acc;
    }
    *n_words = w;
}

static void unpack_words(const u32 *words, int n, int lane, uint16_t *v)
{
    int per_word = 4 / lane;
    for (int i = 0; i < n; i++) {
        u32 word = words[i / per_word];
        int k = i % per_word;
        v[i] = (uint16_t)((lane == 4) ? word : (word >> (8 * lane * k)) & ((1u << (8 * lane)) - 1u));
    }
}

int main(void)
{
    uint16_t x[N_IN], y[N_OUT];
    u32 words_in[N_IN], words_out[N_OUT];
    int n_words_in, n_words_out = (N_OUT * OUT_LANE + 3) / 4;
    uint64_t t0, t1, t2, t3;

    Xil_DCacheDisable();   /* los registros AXI-Lite no deben pasar por la caché */
    gt_enable();

#ifdef SDT
    int status = XEcg_cnn_Initialize(&ip, XPAR_ECG_CNN_0_BASEADDR);
#else
    int status = XEcg_cnn_Initialize(&ip, XPAR_ECG_CNN_0_DEVICE_ID);
#endif
    if (status != XST_SUCCESS) {
        xil_printf("ERROR: no se pudo inicializar ecg_cnn\r\n");
        return -1;
    }
#if USE_INTERRUPT
    if (setup_interrupt() != XST_SUCCESS) {
        xil_printf("ERROR: no se pudo configurar la interrupcion\r\n");
        return -1;
    }
#endif
    xil_printf("ECG_CNN listo: N_IN=%d (ancho %d) N_OUT=%d (ancho %d) IRQ=%d\r\n",
               N_IN, XECG_CNN_CONTROL_WIDTH_X_IN, N_OUT, XECG_CNN_CONTROL_WIDTH_Y_OUT, USE_INTERRUPT);

    for (;;) {
        wait_header();
        for (int i = 0; i < N_IN; i++) {
            uint16_t lo = rx_byte();
            uint16_t hi = rx_byte();
            x[i] = (uint16_t)(lo | (hi << 8));
        }

        t0 = gt_now();
        pack_words(x, N_IN, IN_LANE, words_in, &n_words_in);
        XEcg_cnn_Write_x_in_Words(&ip, 0, (word_type *)words_in, n_words_in);
        t1 = gt_now();

        ip_done = 0;
        XEcg_cnn_Start(&ip);
#if USE_INTERRUPT
        while (!ip_done) { }
#else
        while (!XEcg_cnn_IsDone(&ip)) { }
#endif
        t2 = gt_now();

        XEcg_cnn_Read_y_out_Words(&ip, 0, (word_type *)words_out, n_words_out);
        unpack_words(words_out, N_OUT, OUT_LANE, y);
        t3 = gt_now();

        tx_byte(0x5A); tx_byte(0xA5);
        for (int j = 0; j < N_OUT; j++) tx_u16(y[j]);
        tx_u32((uint32_t)(t1 - t0));
        tx_u32((uint32_t)(t2 - t1));
        tx_u32((uint32_t)(t3 - t2));
    }
    return 0;
}
