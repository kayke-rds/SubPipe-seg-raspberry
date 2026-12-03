/* main_ort.c -- Benchmark multiprocesso com ONNX Runtime:
 *               YOLO26n-seg ou Fast-SCNN.
 *
 * Uso:
 *   ./bench_ort <net> <model.onnx> <dir_imgs> <dir_masks> <dir_out> \
 *               [n_workers] [extra] [warmup] [--rp4]
 *
 *     net    = "yolo26" | "fastscnn"
 *     extra  = yolo26   : (não usado; pode ser "" )
 *              fastscnn : bilinear 0|1 (default 0 = nearest)
 *     warmup = N inferências descartadas p/ timing (default 5);
 *              métricas de segmentação cobrem TODAS as imagens.
 *     --rp4  = coleta de governor + temperatura + throttling (RPi 4)
 *
 * Dependências:
 *   - ONNX Runtime headers + lib (onnxruntime_c_api.h, libonnxruntime.so)
 *   - Funções de pré/pós-processamento da sua implementação original
 *     (image_io.h, preprocess.h, postprocess.h)
 *
 * Compilação típica (RPi 4, ORT instalado em /usr/local):
 *   gcc -O3 -mcpu=cortex-a72 -mfpu=neon-fp-armv8 -mfloat-abi=hard \
 *       main_ort.c -I/usr/local/include/onnxruntime \
 *       -L/usr/local/lib -lonnxruntime \
 *       -I. -lm -o bench_ort
 */
#define _POSIX_C_SOURCE 200809L

#include "onnxruntime_c_api.h"

#include "image_io.h"
#include "preprocess.h"
#include "postprocess.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <time.h>
#include <unistd.h>
#include <math.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <sys/mman.h>
#include <sys/prctl.h>

/* ---------------- constantes (iguais ao benchmark manual) ---------------- */

#define MAX_IN_H   320
#define MAX_IN_W   544
#define MAX_IN_PIX (MAX_IN_H * MAX_IN_W)
#define MAX_OUT_H  (2 * MAX_IN_H)
#define MAX_OUT_W  (2 * MAX_IN_W)

static const float MEAN[3] = { 0.3551499f, 0.5187109f, 0.49404788f };
static const float STD [3] = { 0.11498363f, 0.07658384f, 0.14597918f };

typedef enum { NET_YOLO26, NET_FASTSCNN } NetKind;

typedef struct {
    NetKind     kind;
    const char *name;
    const char *onnx_path;
    int         in_h, in_w;
    int         out_h, out_w;
    int         bilinear;
} NetConfig;

/* ---------------- ONNX Runtime: estado por worker ---------------- */

typedef struct {
    const OrtApi       *api;
    OrtEnv             *env;
    OrtSession         *session;
    OrtMemoryInfo      *mem_info;
    OrtSessionOptions  *sess_opts;

    /* nomes de entrada/saída (strings do modelo) */
    char  *input_name;
    char **output_names;
    size_t n_outputs;

    /* buffer de entrada reutilizado (NCHW float) */
    float *input_data;
    size_t input_floats;

    /* buffers de saída reutilizados (float*, um por output) */
    float **output_data;
    size_t *output_floats;

    OrtValue *input_tensor;
} OrtCtx;

/* ---------------- Stats (idêntico ao benchmark manual) ---------------- */

typedef struct {
    long   tp, fp, tn, fn;
    size_t processed_metrics;
    size_t warmup_done;
    long   empty_gt_count;
    long   empty_gt_ok;
    double sum_iou_pipe_per_img;
    double sum_iou_bg_per_img;

    size_t processed_measured;
    double t_load, t_pre, t_fwd, t_post, t_infer, t_gt, t_metrics, t_save;
    double cpu_sec_used;
    double wall_sec_used;
    double wall_start_abs;
    double wall_end_abs;

    size_t skipped;
    double peak_rss_kb;
} Stats;

/* ---------------- helpers gerais ---------------- */

static int cmp_str(const void *a, const void *b)
{ return strcmp(*(const char *const *)a, *(const char *const *)b); }

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double cpu_sec(void) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return (double)ru.ru_utime.tv_sec + (double)ru.ru_stime.tv_sec
         + ((double)ru.ru_utime.tv_usec + (double)ru.ru_stime.tv_usec) * 1e-6;
}

static double peak_ram_mb(void) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return (double)ru.ru_maxrss / 1024.0;
}

static int has_ext(const char *n, const char *e) {
    size_t ln = strlen(n), le = strlen(e);
    if (ln < le) return 0;
    for (size_t i = 0; i < le; i++) {
        char a = n[ln - le + i];
        if (a >= 'A' && a <= 'Z') a = (char)(a + 32);
        if (a != e[i]) return 0;
    }
    return 1;
}

static int is_image(const char *n) {
    return has_ext(n, ".jpg") || has_ext(n, ".jpeg") || has_ext(n, ".png")
        || has_ext(n, ".bmp");
}

static void stem_of(const char *n, char *o, size_t cap) {
    const char *d = strrchr(n, '.');
    size_t k = d ? (size_t)(d - n) : strlen(n);
    if (k >= cap) k = cap - 1;
    memcpy(o, n, k); o[k] = '\0';
}

/* ---------------- RP4: governor + térmica (reuso do código anterior) ---------------- */

#define RP4_MAX_CPUS 64
static int  g_gov_cpu_idx[RP4_MAX_CPUS];
static char g_gov_orig[RP4_MAX_CPUS][32];
static int  g_gov_n = 0;

static int rp4_set_governors(void) {
    g_gov_n = 0;
    for (int i = 0; i < RP4_MAX_CPUS; i++) {
        char path[256];
        snprintf(path, sizeof(path),
            "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_governor", i);
        FILE *f = fopen(path, "r");
        if (!f) continue;
        char buf[32] = {0};
        if (!fgets(buf, sizeof(buf), f)) { fclose(f); continue; }
        fclose(f);
        buf[strcspn(buf, "\r\n")] = '\0';
        g_gov_cpu_idx[g_gov_n] = i;
        snprintf(g_gov_orig[g_gov_n], sizeof(g_gov_orig[0]), "%s", buf);
        g_gov_n++;
        if (strcmp(buf, "performance") != 0) {
            FILE *w = fopen(path, "w");
            if (w) { fprintf(w, "performance\n"); fclose(w); }
        }
    }
    return (g_gov_n > 0) ? 0 : -1;
}

static void rp4_restore_governors(void) {
    for (int i = 0; i < g_gov_n; i++) {
        char path[256];
        snprintf(path, sizeof(path),
            "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_governor",
            g_gov_cpu_idx[i]);
        FILE *w = fopen(path, "w");
        if (w) { fprintf(w, "%s\n", g_gov_orig[i]); fclose(w); }
    }
}

static unsigned rp4_read_throttled(void) {
    FILE *p = popen("vcgencmd get_throttled 2>/dev/null", "r");
    if (!p) return 0;
    char buf[128] = {0}; unsigned val = 0;
    if (fgets(buf, sizeof(buf), p)) {
        const char *eq = strchr(buf, '=');
        if (eq) val = (unsigned)strtoul(eq + 1, NULL, 0);
    }
    pclose(p);
    return val;
}

static int g_temp_sysfs_ok = -1;
static double rp4_read_temp_c(void) {
    if (g_temp_sysfs_ok != 0) {
        FILE *f = fopen("/sys/class/thermal/thermal_zone0/temp", "r");
        if (f) {
            long milli = 0; int ok = (fscanf(f, "%ld", &milli) == 1);
            fclose(f);
            if (ok) { g_temp_sysfs_ok = 1; return (double)milli / 1000.0; }
            g_temp_sysfs_ok = 0;
        } else g_temp_sysfs_ok = 0;
    }
    FILE *p = popen("vcgencmd measure_temp 2>/dev/null", "r");
    if (!p) return -1.0;
    char buf[64] = {0}; double t = -1.0;
    if (fgets(buf, sizeof(buf), p)) {
        const char *eq = strchr(buf, '=');
        if (eq) t = atof(eq + 1);
    }
    pclose(p);
    return t;
}

static pid_t rp4_start_thermal(const char *log_path) {
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid > 0) return pid;
    prctl(PR_SET_PDEATHSIG, SIGTERM);
    if (getppid() == 1) _exit(1);
    FILE *log = fopen(log_path, "w");
    if (!log) _exit(1);
    fprintf(log, "t_mono,temp_c\n"); fflush(log);
    for (;;) {
        double t = now_sec(), temp = rp4_read_temp_c();
        fprintf(log, "%.6f,%.3f\n", t, temp); fflush(log);
        struct timespec ts = { .tv_sec = 0, .tv_nsec = 500L * 1000L * 1000L };
        nanosleep(&ts, NULL);
    }
}

static void rp4_analyze_thermal(const char *log_path, double t0, double t1,
                                double *meanv, double *maxv, double *minv,
                                size_t *n_samples) {
    *meanv = 0; *maxv = 0; *minv = 0; *n_samples = 0;
    if (!(t1 > t0)) return;
    FILE *f = fopen(log_path, "r");
    if (!f) return;
    char line[256];
    if (!fgets(line, sizeof(line), f)) { fclose(f); return; }
    double sum = 0, mx = -1e300, mn = 1e300; size_t n = 0;
    while (fgets(line, sizeof(line), f)) {
        double t, temp;
        if (sscanf(line, "%lf,%lf", &t, &temp) != 2) continue;
        if (t < t0 || t > t1 || temp <= 0.0) continue;
        sum += temp; n++;
        if (temp > mx) mx = temp;
        if (temp < mn) mn = temp;
    }
    fclose(f);
    if (n) { *meanv = sum/n; *maxv = mx; *minv = mn; *n_samples = n; }
}

/* ---------------- ONNX Runtime: init / run / cleanup ---------------- */

#define ORT_CHECK(expr) do { \
    OrtStatus *_s = (expr); \
    if (_s) { \
        fprintf(stderr, "ORT error %s:%d: %s\n", __FILE__, __LINE__, \
                ort_api->GetErrorMessage(_s)); \
        ort_api->ReleaseStatus(_s); \
        return -1; \
    } \
} while (0)

static int ort_init_ctx(const NetConfig *cfg, OrtCtx *ctx) {
    ctx->api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!ctx->api) return -1;
    const OrtApi *ort_api = ctx->api;

    ORT_CHECK(ort_api->CreateEnv(ORT_LOGGING_LEVEL_WARNING,
                                 "bench_ort", &ctx->env));
    ORT_CHECK(ort_api->CreateSessionOptions(&ctx->sess_opts));

    /* 1 thread intra-op: paralelismo fica entre workers (fork) */
    ORT_CHECK(ort_api->SetIntraOpNumThreads(ctx->sess_opts, 1));
    ORT_CHECK(ort_api->SetSessionGraphOptimizationLevel(
        ctx->sess_opts, ORT_ENABLE_ALL));

    ORT_CHECK(ort_api->CreateSession(ctx->env, cfg->onnx_path,
                                     ctx->sess_opts, &ctx->session));

    ORT_CHECK(ort_api->CreateCpuMemoryInfo(OrtArenaAllocator,
                                           OrtMemTypeDefault, &ctx->mem_info));

    /* ---- inspeciona entradas ---- */
    size_t n_inputs = 0, n_outputs = 0;
    ORT_CHECK(ort_api->SessionGetInputCount(ctx->session, &n_inputs));
    ORT_CHECK(ort_api->SessionGetOutputCount(ctx->session, &n_outputs));
    if (n_inputs != 1) {
        fprintf(stderr, "modelo tem %zu entradas; esperado 1\n", n_inputs);
        return -1;
    }
    ctx->n_outputs = n_outputs;

    OrtAllocator *allocator = NULL;
    ORT_CHECK(ort_api->GetAllocatorWithDefaultOptions(&allocator));

    {
        char *iname = NULL;
        ORT_CHECK(ort_api->SessionGetInputName(ctx->session, 0,
                                                allocator, &iname));
        ctx->input_name = strdup(iname);
        ORT_CHECK(ort_api->AllocatorFree(allocator, iname));
    }

    ctx->output_names = calloc(n_outputs, sizeof(char *));
    for (size_t i = 0; i < n_outputs; i++) {
        char *oname = NULL;
        ORT_CHECK(ort_api->SessionGetOutputName(ctx->session, i,
                                                allocator, &oname));
        ctx->output_names[i] = strdup(oname);
        ORT_CHECK(ort_api->AllocatorFree(allocator, oname));
    }

    /* ---- buffer de entrada reutilizado ---- */
    ctx->input_floats = (size_t)3 * cfg->in_h * cfg->in_w;
    ctx->input_data = (float *)aligned_alloc(64,
                            ctx->input_floats * sizeof(float));
    if (!ctx->input_data) return -1;

    int64_t in_shape[4] = { 1, 3, cfg->in_h, cfg->in_w };
    ORT_CHECK(ort_api->CreateTensorWithDataAsOrtValue(
        ctx->mem_info, ctx->input_data,
        ctx->input_floats * sizeof(float),
        in_shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        &ctx->input_tensor));

    /* ---- buffers de saída: alocados no primeiro Run, reutilizados ---- */
    ctx->output_data = calloc(n_outputs, sizeof(float *));
    ctx->output_floats = calloc(n_outputs, sizeof(size_t));


    for (size_t i = 0; i < n_outputs; i++) {
            OrtTypeInfo *type_info = NULL;
            ORT_CHECK(ort_api->SessionGetOutputTypeInfo(ctx->session, i, &type_info));

            const OrtTensorTypeAndShapeInfo *tensor_info = NULL;
            ORT_CHECK(ort_api->CastTypeInfoToTensorInfo(type_info, &tensor_info));

            size_t num_dims = 0;
            ORT_CHECK(ort_api->GetDimensionsCount(tensor_info, &num_dims));

            int64_t dims[8] = {0};
            if (num_dims > 8) {
                ort_api->ReleaseTypeInfo(type_info);
                return -1;
            }
            ORT_CHECK(ort_api->GetDimensions(tensor_info, dims, num_dims));
            ort_api->ReleaseTypeInfo(type_info);

            size_t total_elems = 1;
            for (size_t d = 0; d < num_dims; d++)
                total_elems *= (dims[d] > 0) ? (size_t)dims[d] : 1;

            ctx->output_floats[i] = total_elems;
            ctx->output_data[i] = (float *)aligned_alloc(64,
                                    total_elems * sizeof(float));
            if (!ctx->output_data[i]) return -1;
        }

    return 0;
}

static void ort_free_ctx(OrtCtx *ctx) {
    const OrtApi *api = ctx->api;
    if (ctx->input_tensor) api->ReleaseValue(ctx->input_tensor);
    if (ctx->mem_info)     api->ReleaseMemoryInfo(ctx->mem_info);
    if (ctx->session)      api->ReleaseSession(ctx->session);
    if (ctx->sess_opts)    api->ReleaseSessionOptions(ctx->sess_opts);
    if (ctx->env)          api->ReleaseEnv(ctx->env);
    free(ctx->input_name);
    for (size_t i = 0; i < ctx->n_outputs; i++) {
        free(ctx->output_names[i]);
        free(ctx->output_data[i]);
    }
    free(ctx->output_names);
    free(ctx->output_data);
    free(ctx->output_floats);
    free(ctx->input_data);
}

/* ---------------- inferência por rede (delega ao ORT) ---------------- */

/* Pré-processamento: você mantém suas funções.
 * A diferença é que agora o destino é `ctx->input_data` (buffer reutilizado)
 * em vez de um array estático local. */
static void prep_input(const NetConfig *cfg, const OrtCtx *ctx,
                       const uint8_t *img, int sw, int sh,
                       LetterboxInfo *lb)
{
    if (cfg->kind == NET_YOLO26)
        letterbox_image_rgb_to_nchw(img, sh, sw, ctx->input_data,
                                    cfg->in_h, cfg->in_w, lb);
    else
        letterbox_image_rgb_to_nchw_norm(img, sh, sw, ctx->input_data,
                                         cfg->in_h, cfg->in_w,
                                         MEAN, STD, lb);
}

/* Executa o ORT. Retorna 0 em sucesso. */
static int ort_run(const NetConfig *cfg, OrtCtx *ctx) {
    const OrtApi *api = ctx->api;

    OrtValue *outputs[8] = {0};
    if (ctx->n_outputs > 8) return -1;

    OrtStatus *st = api->Run(ctx->session, NULL,
                             (const char *const *)&ctx->input_name,
                             (const OrtValue *const *)&ctx->input_tensor,
                             1,
                             (const char *const *)ctx->output_names,
                             ctx->n_outputs, outputs);
    if (st) {
        fprintf(stderr, "ORT Run error: %s\n", api->GetErrorMessage(st));
        api->ReleaseStatus(st);
        return -1;
    }

    /* copia saídas para buffers reutilizados (float*) */
    for (size_t i = 0; i < ctx->n_outputs; i++) {
        float *data = NULL;
        st = api->GetTensorMutableData(outputs[i], (void **)&data);
        if (st) { api->ReleaseStatus(st); return -1; }
        memcpy(ctx->output_data[i], data,
               ctx->output_floats[i] * sizeof(float));
        api->ReleaseValue(outputs[i]);
    }
    return 0;
}

/* Pós-processamento: também mantém suas funções, mas lê de ctx->output_data */
static void postprocess_mask(const NetConfig *cfg, const OrtCtx *ctx,
                             uint8_t *pred_mask)
{
    if (cfg->kind == NET_YOLO26) {
        /* adapte para receber os dois tensores como float* */
        decode_mask_for_detection((const float *)ctx->output_data[1],
                                  (const float *)ctx->output_data[0],
                                  0, cfg->in_h, cfg->in_w, pred_mask);
    } else {
            if (cfg->bilinear)
                fastscnn_binarize_bilinear_fp32(ctx->output_data[0],
                                                cfg->in_h / 8, cfg->in_w / 8,
                                                pred_mask, cfg->in_h, cfg->in_w);
            else
                fastscnn_binarize_fp32(ctx->output_data[0],
                                       cfg->in_h * cfg->in_w, pred_mask);
        }
}

/* ---------------- worker ---------------- */

static void run_worker(int wid, int n_workers, int n_warmup,
                       const NetConfig *cfg, char **files, size_t n_files,
                       const char *dir_imgs, const char *dir_masks,
                       const char *dir_out, Stats *st, double *all_times)
{
    memset(st, 0, sizeof(*st));

    OrtCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    if (ort_init_ctx(cfg, &ctx) < 0) {
        fprintf(stderr, "[worker %d] falha ao inicializar ORT\n", wid);
        _exit(1);
    }

    char *csv_buf = NULL; size_t csv_len = 0;
    FILE *csv = open_memstream(&csv_buf, &csv_len);
    if (csv)
        fprintf(csv,
                "stem,phase,tp,fp,tn,fn,"
                "iou,iou_bg,miou,dice,precision,recall,"
                "infer_ms,pre_ms,fwd_ms,post_ms,load_ms,gt_ms,save_ms\n");

    static uint8_t gt_320    [MAX_IN_PIX];
    static uint8_t pred_mask [MAX_IN_PIX];
    static uint8_t comp_rgb  [MAX_OUT_H * MAX_OUT_W * 3];

    const int IN_PIX = cfg->in_h * cfg->in_w;
    int warmup_remaining = n_warmup;
    int measuring = 0;

    for (size_t i = (size_t)wid; i < n_files; i += (size_t)n_workers) {
        char img_path[1024], mask_path[1024], out_path[1024], stem[256];

        stem_of(files[i], stem, sizeof(stem));
        snprintf(img_path,  sizeof(img_path),  "%s/%s",     dir_imgs,  files[i]);
        snprintf(mask_path, sizeof(mask_path), "%s/%s.png", dir_masks, stem);
        snprintf(out_path,  sizeof(out_path),  "%s/%s_composite.png",
                 dir_out, stem);

        const int is_warmup = (warmup_remaining > 0);

        double tl0 = now_sec();
        int sw, sh;
        uint8_t *img = load_image_rgb(img_path, &sw, &sh);
        double tl1 = now_sec();
        if (!img) { st->skipped++; continue; }

        int gw, gh;
        uint8_t *gt_rgb = load_image_rgb(mask_path, &gw, &gh);
        if (!gt_rgb) { free_image(img); st->skipped++; continue; }

        if (!measuring && !is_warmup) {
            measuring = 1;
            st->cpu_sec_used   = cpu_sec();
            st->wall_start_abs = now_sec();
        }

        /* ---- inferência via ORT ---- */
        LetterboxInfo lb;
        double t0 = now_sec();
        prep_input(cfg, &ctx, img, sw, sh, &lb);
        double t1 = now_sec();

        int run_ok = (ort_run(cfg, &ctx) == 0);
        double t2 = now_sec();

        if (!run_ok) {
            free_image(gt_rgb); free_image(img);
            st->skipped++; continue;
        }

        postprocess_mask(cfg, &ctx, pred_mask);
        double t3 = now_sec();

        if (is_warmup) {
            warmup_remaining--; st->warmup_done++;
        } else {
            st->processed_measured++;
            st->t_load  += tl1 - tl0;
            st->t_pre   += t1 - t0;
            st->t_fwd   += t2 - t1;
            st->t_post  += t3 - t2;
            st->t_infer += t3 - t0;
            all_times[i] = (t3 - t0) * 1000.0;
        }

        /* ---- GT → 0/255 → letterbox ---- */
        double tg0 = now_sec();
        uint8_t *gt_gray = (uint8_t *)malloc((size_t)gw * gh);
        if (!gt_gray) { free_image(gt_rgb); free_image(img); continue; }
        for (int k = 0; k < gw * gh; k++) {
            uint8_t r = gt_rgb[k*3+0], g = gt_rgb[k*3+1], b = gt_rgb[k*3+2];
            gt_gray[k] = (r > 60 && r > g + 30 && r > b + 30) ? 255 : 0;
        }
        free_image(gt_rgb);
        letterbox_mask_nearest(gt_gray, gh, gw, gt_320,
                               cfg->in_h, cfg->in_w, &lb);
        free(gt_gray);
        double tg1 = now_sec();
        if (!is_warmup) st->t_gt += tg1 - tg0;

        /* ---- matriz de confusão (SEMPRE) ---- */
        double tm0 = now_sec();
        int tp = 0, fp = 0, tn = 0, fn = 0;
        for (int k = 0; k < IN_PIX; k++) {
            int p = pred_mask[k] != 0, g = gt_320[k] != 0;
            if      ( p &&  g) tp++;
            else if ( p && !g) fp++;
            else if (!p &&  g) fn++;
            else               tn++;
        }
        if (tp + fn == 0) {
            st->empty_gt_count++;
            if (tp + fp == 0) st->empty_gt_ok++;
        }
        float iou_pipe = (tp+fp+fn) == 0 ? 1.0f
                       : (float)tp / (float)(tp+fp+fn);
        float iou_bg = (tn+fn+fp) == 0 ? 1.0f
                     : (float)tn / (float)(tn+fn+fp);
        float miou = 0.5f * (iou_pipe + iou_bg);
        float dice = (2*tp+fp+fn) == 0 ? 1.0f
                   : 2.0f * (float)tp / (float)(2*tp+fp+fn);
        float prec = (tp+fp) == 0 ? 0.0f : (float)tp / (float)(tp+fp);
        float rec  = (tp+fn) == 0 ? 0.0f : (float)tp / (float)(tp+fn);
        double tm1 = now_sec();
        if (!is_warmup) st->t_metrics += tm1 - tm0;

        st->tp += tp; st->fp += fp; st->tn += tn; st->fn += fn;
        st->sum_iou_pipe_per_img += iou_pipe;
        st->sum_iou_bg_per_img   += iou_bg;
        st->processed_metrics++;

        /* ---- composição visual (só medição) ---- */
        double ts0 = now_sec(), ts1 = ts0;
        if (!is_warmup) {
            compose_output(img, sw, sh, gt_320, pred_mask,
                           cfg->in_w, cfg->in_h, &lb, comp_rgb);
            save_rgb_png(out_path, comp_rgb, cfg->out_w, cfg->out_h);
            ts1 = now_sec();
            st->t_save += ts1 - ts0;
        }

        free_image(img);

        if (csv) {
            if (is_warmup) {
                fprintf(csv,
                        "%s,warmup,%d,%d,%d,%d,"
                        "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,,,,,,,\n",
                        stem, tp, fp, tn, fn,
                        iou_pipe, iou_bg, miou, dice, prec, rec);
            } else {
                fprintf(csv,
                        "%s,measure,%d,%d,%d,%d,"
                        "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,"
                        "%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                        stem, tp, fp, tn, fn,
                        iou_pipe, iou_bg, miou, dice, prec, rec,
                        (t3-t0)*1000.0,
                        (t1-t0)*1000.0, (t2-t1)*1000.0, (t3-t2)*1000.0,
                        (tl1-tl0)*1000.0, (tg1-tg0)*1000.0, (ts1-ts0)*1000.0);
            }
        }
    }

    if (measuring) {
        st->wall_end_abs  = now_sec();
        st->cpu_sec_used  = cpu_sec() - st->cpu_sec_used;
        st->wall_sec_used = st->wall_end_abs - st->wall_start_abs;
    }

    if (csv) {
        fclose(csv);
        char csv_path[1024];
        snprintf(csv_path, sizeof(csv_path), "%s/metrics_worker_%d.csv",
                 dir_out, wid);
        FILE *fp = fopen(csv_path, "wb");
        if (fp) { fwrite(csv_buf, 1, csv_len, fp); fclose(fp); }
        free(csv_buf);
    }

    st->peak_rss_kb = peak_ram_mb() * 1024.0;
    ort_free_ctx(&ctx);
}

/* ---------------- main ---------------- */

int main(int argc, char **argv)
{
    int rp4 = 0;
    char *argv_eff[64]; int argc_eff = 0;
    for (int i = 0; i < argc && argc_eff < 64; i++) {
        if (strcmp(argv[i], "--rp4") == 0) { rp4 = 1; continue; }
        argv_eff[argc_eff++] = argv[i];
    }

    if (argc_eff < 6) {
        fprintf(stderr,
                "uso: %s <net> <model.onnx> <dir_imgs> <dir_masks> <dir_out> "
                "[n_workers] [extra] [warmup] [--rp4]\n"
                "  net    = yolo26 | fastscnn\n"
                "  extra  = fastscnn : bilinear 0|1 (default 0 = nearest)\n"
                "  warmup = inferências descartadas p/ timing (default 5)\n"
                "  --rp4  = coleta específica de Raspberry Pi 4\n",
                argv_eff[0]);
        return 1;
    }

    const char *net_name   = argv_eff[1];
    const char *onnx_path  = argv_eff[2];
    const char *dir_imgs   = argv_eff[3];
    const char *dir_masks  = argv_eff[4];
    const char *dir_out    = argv_eff[5];

    NetConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.onnx_path = onnx_path;

    if (strcmp(net_name, "yolo26") == 0) {
        cfg.kind = NET_YOLO26; cfg.name = "yolo26";
        cfg.in_h = 320; cfg.in_w = 320;
        cfg.out_h = 640; cfg.out_w = 640;
    } else if (strcmp(net_name, "fastscnn") == 0) {
        cfg.kind = NET_FASTSCNN; cfg.name = "fastscnn";
        cfg.in_h = 320; cfg.in_w = 544;
        cfg.out_h = 640; cfg.out_w = 1088;
        cfg.bilinear = (argc_eff > 7) ? atoi(argv_eff[7]) : 0;
    } else {
        fprintf(stderr, "net desconhecida: '%s'\n", net_name);
        return 1;
    }

    int n_workers = (argc_eff > 6) ? atoi(argv_eff[6])
                                   : (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (n_workers < 1) n_workers = 1;
    if (n_workers > 32) n_workers = 32;

    int n_warmup = (argc_eff > 8) ? atoi(argv_eff[8]) : 5;
    if (n_warmup < 0) n_warmup = 0;

    mkdir(dir_out, 0755);

    char thermal_log[1024] = {0};
    pid_t thermal_pid = -1;
    unsigned thr0 = 0;

    if (rp4) {
        printf("[rp4] travando governor em performance...\n");
        if (rp4_set_governors() < 0)
            printf("[rp4] AVISO: sem acesso a cpufreq (rodar com sudo?)\n");
        thr0 = rp4_read_throttled();
        printf("[rp4] throttled (inicial) = 0x%08x\n", thr0);
        snprintf(thermal_log, sizeof(thermal_log), "%s/thermal_log.csv",
                 dir_out);
        thermal_pid = rp4_start_thermal(thermal_log);
        if (thermal_pid < 0)
            printf("[rp4] AVISO: falha ao iniciar monitor térmico\n");
        else
            printf("[rp4] monitor térmico pid=%d\n", (int)thermal_pid);
        printf("\n");
    }

    /* testa carregar o modelo no processo pai (falha rápida antes dos forks) */
    {
        OrtCtx probe; memset(&probe, 0, sizeof(probe));
        if (ort_init_ctx(&cfg, &probe) < 0) {
            fprintf(stderr, "falha ao inicializar ORT com '%s'\n", onnx_path);
            if (rp4) { if (thermal_pid > 0) { kill(thermal_pid, SIGTERM);
                       waitpid(thermal_pid, NULL, 0); } rp4_restore_governors(); }
            return 1;
        }
        ort_free_ctx(&probe);
    }

    DIR *d = opendir(dir_imgs);
    if (!d) { perror("opendir"); return 1; }
    char **files = NULL; size_t n_files = 0, cap = 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] == '.' || !is_image(ent->d_name)) continue;
        if (n_files == cap) {
            cap = cap ? cap * 2 : 64;
            files = (char **)realloc(files, cap * sizeof(char *));
        }
        files[n_files++] = strdup(ent->d_name);
    }
    closedir(d);
    if (n_files == 0) { fprintf(stderr, "sem imagens em %s\n", dir_imgs); return 1; }
    qsort(files, n_files, sizeof(char *), cmp_str);
    if (n_workers > (int)n_files) n_workers = (int)n_files;

    printf("rede    : %s\n", cfg.name);
    printf("modelo  : %s\n", onnx_path);
    printf("imagens : %zu\n", n_files);
    printf("workers : %d\n", n_workers);
    printf("warmup  : %d por worker\n", n_warmup);
    if (cfg.kind == NET_FASTSCNN)
        printf("upsample: %s\n", cfg.bilinear ? "BILINEAR" : "nearest");
    if (rp4) printf("modo    : --rp4\n");
    printf("saída   : %s\n\n", dir_out);

    Stats *stats = mmap(NULL, n_workers * sizeof(Stats),
                        PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (stats == MAP_FAILED) { perror("mmap stats"); return 1; }

    double *all_times = mmap(NULL, n_files * sizeof(double),
                             PROT_READ | PROT_WRITE,
                             MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (all_times == MAP_FAILED) { perror("mmap times"); return 1; }
    for (size_t i = 0; i < n_files; i++) all_times[i] = -1.0;

    double wall_start = now_sec();
    pid_t *pids = (pid_t *)malloc(n_workers * sizeof(pid_t));
    for (int w = 0; w < n_workers; w++) {
        pid_t pid = fork();
        if (pid < 0) { perror("fork"); return 1; }
        if (pid == 0) {
            run_worker(w, n_workers, n_warmup, &cfg, files, n_files,
                       dir_imgs, dir_masks, dir_out, &stats[w], all_times);
            _exit(0);
        }
        pids[w] = pid;
    }

    int rc = 0;
    for (int w = 0; w < n_workers; w++) {
        int status; waitpid(pids[w], &status, 0);
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) rc = 1;
    }
    double wall_total = now_sec() - wall_start;

    /* ---- agregação (idêntica ao benchmark manual) ---- */
    long tp=0, fp=0, tn=0, fn=0;
    size_t n_measured=0, n_with_metrics=0, n_skipped=0, n_warmup_done=0;
    long empty_gt=0, empty_gt_ok=0;
    double sum_iou_pipe=0, sum_iou_bg=0;
    double t_load=0, t_pre=0, t_fwd=0, t_post=0, t_infer=0, t_gt=0, t_metrics=0, t_save=0;
    double total_cpu=0, max_wall_worker=0, peak_max_kb=0;
    double t_phase_start = INFINITY, t_phase_end = -INFINITY;
    for (int w = 0; w < n_workers; w++) {
        tp += stats[w].tp; fp += stats[w].fp;
        tn += stats[w].tn; fn += stats[w].fn;
        n_measured += stats[w].processed_measured;
        n_with_metrics += stats[w].processed_metrics;
        n_skipped += stats[w].skipped;
        n_warmup_done += stats[w].warmup_done;
        empty_gt += stats[w].empty_gt_count;
        empty_gt_ok += stats[w].empty_gt_ok;
        sum_iou_pipe += stats[w].sum_iou_pipe_per_img;
        sum_iou_bg += stats[w].sum_iou_bg_per_img;
        t_load += stats[w].t_load; t_pre += stats[w].t_pre;
        t_fwd += stats[w].t_fwd; t_post += stats[w].t_post;
        t_infer += stats[w].t_infer; t_gt += stats[w].t_gt;
        t_metrics += stats[w].t_metrics; t_save += stats[w].t_save;
        total_cpu += stats[w].cpu_sec_used;
        if (stats[w].wall_sec_used > 0) {
            if (stats[w].wall_sec_used > max_wall_worker)
                max_wall_worker = stats[w].wall_sec_used;
            if (stats[w].wall_start_abs < t_phase_start)
                t_phase_start = stats[w].wall_start_abs;
            if (stats[w].wall_end_abs > t_phase_end)
                t_phase_end = stats[w].wall_end_abs;
        }
        if (stats[w].peak_rss_kb > peak_max_kb)
            peak_max_kb = stats[w].peak_rss_kb;
    }

    if (n_with_metrics == 0) {
        fprintf(stderr, "nada processado\n");
        return 1;
    }

    const double eps = 1e-7;
    double iou_pipe_glob = (double)tp / ((double)tp + fp + fn + eps);
    double iou_bg_glob = (double)tn / ((double)tn + fn + fp + eps);
    double miou_glob = 0.5 * (iou_pipe_glob + iou_bg_glob);
    double iou_pipe_mean = sum_iou_pipe / (double)n_with_metrics;
    double iou_bg_mean = sum_iou_bg / (double)n_with_metrics;
    double miou_mean = 0.5 * (iou_pipe_mean + iou_bg_mean);
    double dice = 2.0*(double)tp / (2.0*(double)tp + fp + fn + eps);
    double prec = (double)tp / ((double)tp + fp + eps);
    double rec = (double)tp / ((double)tp + fn + eps);

    double fps_total = (wall_total > 0) ? (double)n_measured/wall_total : 0;
    double fps_meas = (max_wall_worker > 0) ? (double)n_measured/max_wall_worker : 0;

    double sum_worker_cpu_pct=0; int n_active=0;
    for (int w = 0; w < n_workers; w++) {
        if (stats[w].wall_sec_used > 0) {
            sum_worker_cpu_pct += 100.0 * stats[w].cpu_sec_used
                                / stats[w].wall_sec_used;
            n_active++;
        }
    }
    double mean_worker_cpu_pct = n_active ? sum_worker_cpu_pct/n_active : 0;
    double agg_cpu_pct = (max_wall_worker > 0)
                       ? 100.0 * total_cpu / max_wall_worker : 0;

    const double nd = (double)n_measured;
    double ms_load = nd>0 ? 1000.0*t_load/nd:0, ms_pre = nd>0 ? 1000.0*t_pre/nd:0;
    double ms_fwd = nd>0 ? 1000.0*t_fwd/nd:0, ms_post = nd>0 ? 1000.0*t_post/nd:0;
    double ms_infer = nd>0 ? 1000.0*t_infer/nd:0, ms_gt = nd>0 ? 1000.0*t_gt/nd:0;
    double ms_metrics = nd>0 ? 1000.0*t_metrics/nd:0, ms_save = nd>0 ? 1000.0*t_save/nd:0;

    size_t valid = 0;
    for (size_t i = 0; i < n_files; i++) if (all_times[i] >= 0.0) valid++;
    double *ts = valid ? (double *)malloc(valid*sizeof(double)) : NULL;
    if (ts) {
        size_t j = 0;
        for (size_t i = 0; i < n_files; i++)
            if (all_times[i] >= 0.0) ts[j++] = all_times[i];
        qsort(ts, valid, sizeof(double), cmp_double);
    }
    double t_mean=0, t_std=0, t_min=0, t_max=0, p50=0, p95=0, p99=0;
    if (valid > 0) {
        t_min = ts[0]; t_max = ts[valid-1];
        double s=0, s2=0;
        for (size_t i=0; i<valid; i++) { s+=ts[i]; s2+=ts[i]*ts[i]; }
        t_mean = s/valid;
        double var = valid>1 ? s2/valid - t_mean*t_mean : 0;
        if (var < 0) var = 0;
        t_std = sqrt(var);
        p50 = ts[(size_t)(0.50*(valid-1))];
        p95 = ts[(size_t)(0.95*(valid-1))];
        p99 = ts[(size_t)(0.99*(valid-1))];
    }

    printf("\n=== Resultado ORT (%s) ===\n", cfg.name);
    printf("  workers=%d   warmup=%zu   medição=%zu   puladas=%zu\n",
           n_workers, n_warmup_done, n_measured, n_skipped);

    printf("\n[MÉTRICAS GLOBAIS — TODAS as imagens]\n");
    printf("  IoU_pipe=%.4f   IoU_bg=%.4f   mIoU=%.4f\n",
           iou_pipe_glob, iou_bg_glob, miou_glob);
    printf("[PER-IMAGE — TODAS as imagens]\n");
    printf("  IoU_pipe=%.4f   IoU_bg=%.4f   mIoU=%.4f  (n=%zu)\n",
           iou_pipe_mean, iou_bg_mean, miou_mean, n_with_metrics);
    printf("[PIPE] Dice=%.4f Prec=%.4f Rec=%.4f\n", dice, prec, rec);
    printf("[CONFUSÃO] TP=%ld FP=%ld TN=%ld FN=%ld\n", tp, fp, tn, fn);

    printf("\n[THROUGHPUT]\n");
    printf("  FPS_total=%.2f  (wall=%.2fs)\n", fps_total, wall_total);
    printf("  FPS_meas =%.2f  (wall_meas=%.2fs)\n", fps_meas, max_wall_worker);
    printf("[CPU/RAM] worker=%.1f%% agg=%.1f%% RAM=%.1f MB\n",
           mean_worker_cpu_pct, agg_cpu_pct, peak_max_kb/1024.0);

    printf("\n[LATÊNCIA infer, ms]\n");
    printf("  mean=%.2f std=%.2f min=%.2f max=%.2f\n",
           t_mean, t_std, t_min, t_max);
    printf("  p50=%.2f p95=%.2f p99=%.2f (n=%zu)\n", p50, p95, p99, valid);

    printf("\n[BREAKDOWN, ms/imagem]\n");
    printf("  pre=%.2f  fwd=%.2f  post=%.2f  => infer=%.2f\n",
           ms_pre, ms_fwd, ms_post, ms_infer);
    printf("  load=%.2f  gt=%.2f  metrics=%.2f  save=%.2f\n",
           ms_load, ms_gt, ms_metrics, ms_save);

    if (empty_gt > 0)
        printf("\n[GT VAZIO] %ld imgs, %ld corretamente vazias (%.1f%%)\n",
               empty_gt, empty_gt_ok,
               100.0*(double)empty_gt_ok/(double)empty_gt);

    if (rp4) {
        unsigned thr1 = rp4_read_throttled();
        unsigned thr_ev = (thr0 | thr1) & 0xFFFF0000u;
        printf("\n[rp4] throttled ini=0x%08x fim=0x%08x\n", thr0, thr1);
        if (thr_ev) printf("  AVISO: throttling detectado: 0x%08x\n", thr_ev);
        else        printf("  nenhum evento de throttling.\n");

        if (thermal_pid > 0) { kill(thermal_pid, SIGTERM);
                               waitpid(thermal_pid, NULL, 0); }
        if (t_phase_end > t_phase_start) {
            double m, mx, mn; size_t ns=0;
            rp4_analyze_thermal(thermal_log, t_phase_start, t_phase_end,
                                &m, &mx, &mn, &ns);
            if (ns) {
                printf("  janela=%.2fs amostras=%zu  temp mean=%.2f min=%.2f max=%.2f °C\n",
                       t_phase_end-t_phase_start, ns, m, mn, mx);
                if (mx >= 80.0)
                    printf("  AVISO: temp_max>=80°C — possível throttling\n");
            }
        }
        const char *keep = getenv("BENCH_KEEP_GOV");
        if (!(keep && strcmp(keep, "1") == 0)) {
            rp4_restore_governors();
            printf("  governors restaurados (BENCH_KEEP_GOV=1 p/ manter)\n");
        }
    }

    for (size_t i = 0; i < n_files; i++) free(files[i]);
    free(files); free(pids); free(ts);
    return rc;
}
