/* main.c -- Benchmark multiprocesso unificado: YOLO26n-seg ou Fast-SCNN INT8.
 *
 * Uso:
 *   ./bench <net> <dir_imgs> <dir_masks> <dir_out> [n_workers] [extra] [warmup]
 *
 *     net    = "yolo26"   | "fastscnn"
 *     extra  = yolo26   : caminho dos pesos  (default: yolo26n_seg_weights.bin)
 *              fastscnn : bilinear 0|1       (default 0 = nearest)
 *     warmup = N inferências descartadas para TIMING/FPS no início de cada
 *              worker (default 10). MÉTRICAS de segmentação são computadas
 *              em TODAS as imagens, incluindo as de warmup.
 */
#define _POSIX_C_SOURCE 200809L

#include "yolo26n_seg.h"
#include "fastscnn_forward.h"
#include "image_io.h"
#include "preprocess.h"
#include "postprocess.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <time.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <sys/mman.h>
#include <math.h>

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
    int         in_h, in_w;
    int         out_h, out_w;
    int         bilinear;
    const char *yolo_weights;
} NetConfig;

typedef struct {
    /* ----- métricas de segmentação (TODAS as imagens, warmup incluso) ----- */
    long   tp, fp, tn, fn;
    size_t processed_metrics;    /* imagens com métricas válidas          */
    size_t warmup_done;          /* imagens que foram só warmup (subconj.)*/
    long   empty_gt_count;
    long   empty_gt_ok;
    double sum_iou_pipe_per_img;
    double sum_iou_bg_per_img;

    /* ----- timing / throughput (APENAS fase de medição) ----- */
    size_t processed_measured;   /* imagens na fase medida (FPS)          */
    double t_load, t_pre, t_fwd, t_post, t_infer, t_gt, t_metrics, t_save;
    double cpu_sec_used;
    double wall_sec_used;

    size_t skipped;
    double peak_rss_kb;
} Stats;

/* ---------------- helpers ---------------- */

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

/* ---------------- init por rede ---------------- */

static int load_yolo_weights(const char *p) {
    float *w = (float *)yolo_weights();
    FILE *f = fopen(p, "rb");
    if (!f) return -1;
    size_t n = fread(w, sizeof(float), YOLO_WEIGHTS_FLOATS, f);
    fclose(f);
    return (n == YOLO_WEIGHTS_FLOATS) ? 0 : -1;
}

static int init_net(const NetConfig *cfg) {
    if (cfg->kind == NET_YOLO26) return load_yolo_weights(cfg->yolo_weights);
    return fastscnn_init("fastscnn_weights.bin", "fastscnn_ppm_fp32.bin");
}

/* ---------------- worker ---------------- */

static void run_worker(int wid, int n_workers, int n_warmup,
                       const NetConfig *cfg, char **files, size_t n_files,
                       const char *dir_imgs, const char *dir_masks,
                       const char *dir_out, Stats *st, double *all_times)
{
    memset(st, 0, sizeof(*st));

    /* CSV em memória: não interfere no timing do loop. */
    char  *csv_buf = NULL;
    size_t csv_len = 0;
    FILE  *csv = open_memstream(&csv_buf, &csv_len);
    if (csv)
        fprintf(csv,
                "stem,phase,tp,fp,tn,fn,"
                "iou,iou_bg,miou,dice,precision,recall,"
                "infer_ms,pre_ms,fwd_ms,post_ms,load_ms,gt_ms,save_ms\n");

    static float   input_nchw[3 * MAX_IN_PIX];
    static uint8_t gt_320    [MAX_IN_PIX];
    static uint8_t pred_mask [MAX_IN_PIX];
    static uint8_t comp_rgb  [MAX_OUT_H * MAX_OUT_W * 3];

    const int IN_PIX = cfg->in_h * cfg->in_w;

    int warmup_remaining = n_warmup;
    int measuring        = 0;

    for (size_t i = (size_t)wid; i < n_files; i += (size_t)n_workers) {
        char img_path[1024], mask_path[1024], out_path[1024], stem[256];

        stem_of(files[i], stem, sizeof(stem));
        snprintf(img_path,  sizeof(img_path),  "%s/%s",     dir_imgs,  files[i]);
        snprintf(mask_path, sizeof(mask_path), "%s/%s.png", dir_masks, stem);
        snprintf(out_path,  sizeof(out_path),  "%s/%s_composite.png",
                 dir_out, stem);

        const int is_warmup = (warmup_remaining > 0);

        /* ---- carga ---- */
        double tl0 = now_sec();
        int sw, sh;
        uint8_t *img = load_image_rgb(img_path, &sw, &sh);
        double tl1 = now_sec();
        if (!img) { st->skipped++; continue; }

        int gw, gh;
        uint8_t *gt_rgb = load_image_rgb(mask_path, &gw, &gh);
        if (!gt_rgb) { free_image(img); st->skipped++; continue; }

        /* ---- transição warmup → medição (timer começa aqui) ---- */
        if (!measuring && !is_warmup) {
            measuring = 1;
            st->cpu_sec_used  = cpu_sec();
            st->wall_sec_used = now_sec();
        }

        /* ---- inferência em 3 etapas ---- */
        LetterboxInfo lb;
        double t0 = now_sec();
        if (cfg->kind == NET_YOLO26)
            letterbox_image_rgb_to_nchw(img, sh, sw, input_nchw,
                                        cfg->in_h, cfg->in_w, &lb);
        else
            letterbox_image_rgb_to_nchw_norm(img, sh, sw, input_nchw,
                                             cfg->in_h, cfg->in_w,
                                             MEAN, STD, &lb);
        double t1 = now_sec();

        if (cfg->kind == NET_YOLO26) {
            yolo_forward(input_nchw);
            if (cfg->kind == NET_YOLO26 && strcmp(stem, "1693574277.173") == 0) {
                const float *o0 = yolo_output0();
                const float *o1 = yolo_output1();
                for (int d = 0; d < 5; d++)
                    printf("C    det %d: box=[%.3f %.3f %.3f %.3f] score=%.6f\n",
                           d, o0[d*38+0], o0[d*38+1], o0[d*38+2], o0[d*38+3], o0[d*38+4]);
                printf("C    proto[0, 0, :4]: [%.5f %.5f %.5f %.5f]\n", o1[0], o1[1], o1[2], o1[3]);
                fflush(stdout);
            }
        }
        else                         fastscnn_forward(input_nchw);
        double t2 = now_sec();

        if (cfg->kind == NET_YOLO26) {
            decode_masks_semantic(yolo_output1(), yolo_output0(),
                                  TOPK, 0.25f, cfg->in_h, cfg->in_w, pred_mask);

        } else {
            int y_zp = fastscnn_output_zp();
            if (cfg->bilinear)
                fastscnn_binarize_bilinear(fastscnn_logits(), 40, 68, y_zp,
                                           pred_mask, cfg->in_h, cfg->in_w);
            else
                fastscnn_binarize(fastscnn_output(), IN_PIX, y_zp, pred_mask);
        }
        double t3 = now_sec();

        if (is_warmup) {
            warmup_remaining--;
            st->warmup_done++;
        } else {
            st->processed_measured++;
            st->t_load  += tl1 - tl0;
            st->t_pre   += t1 - t0;
            st->t_fwd   += t2 - t1;
            st->t_post  += t3 - t2;
            st->t_infer += t3 - t0;
            all_times[i] = (t3 - t0) * 1000.0;
        }

        /* ---- GT → 0/255 → letterbox nearest (sempre) ---- */
        double tg0 = now_sec();
        uint8_t *gt_gray = (uint8_t *)malloc((size_t)gw * gh);
        if (!gt_gray) { free_image(gt_rgb); free_image(img); continue; }
        for (int k = 0; k < gw * gh; k++) {
            uint8_t r = gt_rgb[k*3 + 0];
            uint8_t g = gt_rgb[k*3 + 1];
            uint8_t b = gt_rgb[k*3 + 2];
            gt_gray[k] = (r > 60 && r > g + 30 && r > b + 30) ? 255 : 0;
        }
        free_image(gt_rgb);
        letterbox_mask_nearest(gt_gray, gh, gw, gt_320,
                               cfg->in_h, cfg->in_w, &lb);
        free(gt_gray);
        double tg1 = now_sec();
        if (!is_warmup) st->t_gt += tg1 - tg0;

        /* ---- matriz de confusão + métricas (SEMPRE, inclusive warmup) ---- */
        double tm0 = now_sec();
        int tp = 0, fp = 0, tn = 0, fn = 0;
        for (int k = 0; k < IN_PIX; k++) {
            int p = pred_mask[k] != 0;
            int g = gt_320[k]    != 0;
            if      ( p &&  g) tp++;
            else if ( p && !g) fp++;
            else if (!p &&  g) fn++;
            else               tn++;
        }
        int gt_sum = tp + fn, pr_sum = tp + fp;
        if (gt_sum == 0) {
            st->empty_gt_count++;
            if (pr_sum == 0) st->empty_gt_ok++;
        }
        float iou_pipe = (tp+fp+fn) == 0 ? 1.0f
                       : (float)tp / (float)(tp+fp+fn);
        int bg_tp = tn, bg_fp = fn, bg_fn = fp;
        float iou_bg   = (bg_tp+bg_fp+bg_fn) == 0 ? 1.0f
                       : (float)bg_tp / (float)(bg_tp+bg_fp+bg_fn);
        float miou     = 0.5f * (iou_pipe + iou_bg);
        float dice     = (2*tp+fp+fn) == 0 ? 1.0f
                       : 2.0f * (float)tp / (float)(2*tp+fp+fn);
        float prec     = (tp+fp) == 0 ? 0.0f : (float)tp / (float)(tp+fp);
        float rec      = (tp+fn) == 0 ? 0.0f : (float)tp / (float)(tp+fn);
        double tm1 = now_sec();
        if (!is_warmup) st->t_metrics += tm1 - tm0;

        st->tp += tp; st->fp += fp; st->tn += tn; st->fn += fn;
        st->sum_iou_pipe_per_img += iou_pipe;
        st->sum_iou_bg_per_img   += iou_bg;
        st->processed_metrics++;

        /* ---- composição visual (SÓ fase de medição) ---- */
        double ts0 = now_sec(), ts1 = ts0;
        if (!is_warmup) {
            compose_output(img, sw, sh, gt_320, pred_mask,
                           cfg->in_w, cfg->in_h, &lb, comp_rgb);
            save_rgb_png(out_path, comp_rgb, cfg->out_w, cfg->out_h);
            ts1 = now_sec();
            st->t_save += ts1 - ts0;
        }

        free_image(img);

        /* ---- CSV (linha sempre; tempos só na fase medida) ---- */
        if (csv) {
            if (is_warmup) {
                fprintf(csv,
                        "%s,warmup,%d,%d,%d,%d,"
                        "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,,,,,,,\n",
                        stem, tp, fp, tn, fn,
                        iou_pipe, iou_bg, miou, dice, prec, rec);
            } else {
                const double infer_ms = (t3 - t0) * 1000.0;
                fprintf(csv,
                        "%s,measure,%d,%d,%d,%d,"
                        "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,"
                        "%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                        stem, tp, fp, tn, fn,
                        iou_pipe, iou_bg, miou, dice, prec, rec,
                        infer_ms,
                        (t1-t0)*1000.0, (t2-t1)*1000.0, (t3-t2)*1000.0,
                        (tl1-tl0)*1000.0, (tg1-tg0)*1000.0, (ts1-ts0)*1000.0);
            }
        }
    }

    /* fecha a janela de medição */
    if (measuring) {
        double cpu_end  = cpu_sec();
        double wall_end = now_sec();
        st->cpu_sec_used  = cpu_end  - st->cpu_sec_used;
        st->wall_sec_used = wall_end - st->wall_sec_used;
    }

    /* despeja CSV no disco de uma vez */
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
}

/* ---------------- main ---------------- */

int main(int argc, char **argv)
{
    if (argc < 5) {
        fprintf(stderr,
                "uso: %s <net> <dir_imgs> <dir_masks> <dir_out> "
                "[n_workers] [extra] [warmup]\n"
                "  net    = yolo26 | fastscnn\n"
                "  extra  = yolo26   : caminho dos pesos "
                "(default: yolo26n_seg_weights.bin)\n"
                "           fastscnn : bilinear 0|1 (default 0 = nearest)\n"
                "  warmup = inferências descartadas para TIMING (default 10);\n"
                "           métricas de segmentação são computadas em todas\n",
                argv[0]);
        return 1;
    }

    const char *net_name  = argv[1];
    const char *dir_imgs  = argv[2];
    const char *dir_masks = argv[3];
    const char *dir_out   = argv[4];

    NetConfig cfg;
    memset(&cfg, 0, sizeof(cfg));

    if (strcmp(net_name, "yolo26") == 0) {
        cfg.kind         = NET_YOLO26;
        cfg.name         = "yolo26";
        cfg.in_h = 320;  cfg.in_w  = 320;
        cfg.out_h = 640; cfg.out_w = 640;
        cfg.yolo_weights = (argc > 6) ? argv[6]
                                      : "yolo26n_seg_weights.bin";
    } else if (strcmp(net_name, "fastscnn") == 0) {
        cfg.kind         = NET_FASTSCNN;
        cfg.name         = "fastscnn";
        cfg.in_h = 320;  cfg.in_w  = 544;
        cfg.out_h = 640; cfg.out_w = 1088;
        cfg.bilinear     = (argc > 6) ? atoi(argv[6]) : 0;
    } else {
        fprintf(stderr, "net desconhecida: '%s'\n", net_name);
        return 1;
    }

    int n_workers = (argc > 5) ? atoi(argv[5])
                               : (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (n_workers < 1)  n_workers = 1;
    if (n_workers > 32) n_workers = 32;

    int n_warmup = (argc > 7) ? atoi(argv[7]) : 0;
    if (n_warmup < 0) n_warmup = 0;

    mkdir(dir_out, 0755);

    if (init_net(&cfg) < 0) {
        fprintf(stderr, "falha ao inicializar '%s'\n", cfg.name);
        return 1;
    }

    DIR *d = opendir(dir_imgs);
    if (!d) { perror("opendir"); return 1; }
    char **files = NULL;
    size_t n_files = 0, cap = 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] == '.') continue;
        if (!is_image(ent->d_name)) continue;
        if (n_files == cap) {
            cap = cap ? cap * 2 : 64;
            files = (char **)realloc(files, cap * sizeof(char *));
        }
        files[n_files++] = strdup(ent->d_name);
    }
    closedir(d);
    if (n_files == 0) {
        fprintf(stderr, "sem imagens em %s\n", dir_imgs);
        return 1;
    }
    qsort(files, n_files, sizeof(char *), cmp_str);

    if (n_workers > (int)n_files) n_workers = (int)n_files;

    printf("rede    : %s\n", cfg.name);
    printf("imagens : %zu\n", n_files);
    printf("workers : %d\n", n_workers);
    printf("warmup  : %d por worker (só p/ timing; métricas cobrem todas)\n",
           n_warmup);
    if (cfg.kind == NET_FASTSCNN)
        printf("upsample: %s\n", cfg.bilinear ? "BILINEAR" : "nearest");
    else
        printf("pesos   : %s\n", cfg.yolo_weights);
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
        int status;
        waitpid(pids[w], &status, 0);
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) rc = 1;
    }
    double wall_total = now_sec() - wall_start;

    /* ---- agregação ---- */
    long   tp = 0, fp = 0, tn = 0, fn = 0;
    size_t n_measured = 0, n_with_metrics = 0, n_skipped = 0, n_warmup_done = 0;
    long   empty_gt = 0, empty_gt_ok = 0;
    double sum_iou_pipe = 0.0, sum_iou_bg = 0.0;
    double t_load = 0, t_pre = 0, t_fwd = 0, t_post = 0, t_infer = 0;
    double t_gt = 0, t_metrics = 0, t_save = 0;
    double total_cpu = 0.0, max_wall_worker = 0.0;
    double peak_max_kb = 0.0;
    for (int w = 0; w < n_workers; w++) {
        tp += stats[w].tp; fp += stats[w].fp;
        tn += stats[w].tn; fn += stats[w].fn;
        n_measured       += stats[w].processed_measured;
        n_with_metrics   += stats[w].processed_metrics;
        n_skipped        += stats[w].skipped;
        n_warmup_done    += stats[w].warmup_done;
        empty_gt         += stats[w].empty_gt_count;
        empty_gt_ok      += stats[w].empty_gt_ok;
        sum_iou_pipe     += stats[w].sum_iou_pipe_per_img;
        sum_iou_bg       += stats[w].sum_iou_bg_per_img;

        t_load    += stats[w].t_load;
        t_pre     += stats[w].t_pre;
        t_fwd     += stats[w].t_fwd;
        t_post    += stats[w].t_post;
        t_infer   += stats[w].t_infer;
        t_gt      += stats[w].t_gt;
        t_metrics += stats[w].t_metrics;
        t_save    += stats[w].t_save;

        total_cpu += stats[w].cpu_sec_used;
        if (stats[w].wall_sec_used > max_wall_worker)
            max_wall_worker = stats[w].wall_sec_used;
        if (stats[w].peak_rss_kb > peak_max_kb)
            peak_max_kb = stats[w].peak_rss_kb;
    }

    if (n_with_metrics == 0) {
        fprintf(stderr, "nada processado (puladas=%zu, warmup=%zu)\n",
                n_skipped, n_warmup_done);
        return 1;
    }
    if (n_measured == 0) {
        fprintf(stderr,
                "AVISO: nenhuma imagem sobrou para a fase de medição "
                "(warmup=%zu por worker cobre todas as imagens do worker). "
                "Timing e FPS ficarão zerados.\n", n_warmup_done);
    }

    const double eps = 1e-7;

    double iou_pipe_glob = (double)tp / ((double)tp + fp + fn + eps);
    double iou_bg_glob   = (double)tn / ((double)tn + fn + fp + eps);
    double miou_glob     = 0.5 * (iou_pipe_glob + iou_bg_glob);

    double iou_pipe_mean = sum_iou_pipe / (double)n_with_metrics;
    double iou_bg_mean   = sum_iou_bg   / (double)n_with_metrics;
    double miou_mean     = 0.5 * (iou_pipe_mean + iou_bg_mean);

    double dice = 2.0 * (double)tp / (2.0 * (double)tp + fp + fn + eps);
    double prec = (double)tp / ((double)tp + fp + eps);
    double rec  = (double)tp / ((double)tp + fn + eps);

    double fps_total = (wall_total > 0.0)
                       ? (double)n_measured / wall_total : 0.0;
    double fps_meas  = (max_wall_worker > 0.0)
                       ? (double)n_measured / max_wall_worker : 0.0;

    double sum_worker_cpu_pct = 0.0;
    int    n_active = 0;
    for (int w = 0; w < n_workers; w++) {
        if (stats[w].wall_sec_used > 0.0) {
            sum_worker_cpu_pct += 100.0
                * stats[w].cpu_sec_used / stats[w].wall_sec_used;
            n_active++;
        }
    }
    double mean_worker_cpu_pct = n_active ? sum_worker_cpu_pct / n_active : 0.0;
    double agg_cpu_pct = (max_wall_worker > 0.0)
                         ? 100.0 * total_cpu / max_wall_worker : 0.0;

    const double nd = (double)n_measured;
    double ms_load    = nd > 0 ? 1000.0 * t_load    / nd : 0.0;
    double ms_pre     = nd > 0 ? 1000.0 * t_pre     / nd : 0.0;
    double ms_fwd     = nd > 0 ? 1000.0 * t_fwd     / nd : 0.0;
    double ms_post    = nd > 0 ? 1000.0 * t_post    / nd : 0.0;
    double ms_infer   = nd > 0 ? 1000.0 * t_infer   / nd : 0.0;
    double ms_gt      = nd > 0 ? 1000.0 * t_gt      / nd : 0.0;
    double ms_metrics = nd > 0 ? 1000.0 * t_metrics / nd : 0.0;
    double ms_save    = nd > 0 ? 1000.0 * t_save    / nd : 0.0;

    /* distribuição do t_infer (apenas medição) */
    size_t valid = 0;
    for (size_t i = 0; i < n_files; i++) if (all_times[i] >= 0.0) valid++;
    double *ts = (valid > 0) ? (double *)malloc(valid * sizeof(double)) : NULL;
    if (ts) {
        size_t j = 0;
        for (size_t i = 0; i < n_files; i++)
            if (all_times[i] >= 0.0) ts[j++] = all_times[i];
        qsort(ts, valid, sizeof(double), cmp_double);
    }
    double t_mean = 0.0, t_std = 0.0, t_min = 0.0, t_max = 0.0;
    double p50 = 0.0, p95 = 0.0, p99 = 0.0;
    if (valid > 0) {
        t_min = ts[0];
        t_max = ts[valid - 1];
        double s = 0.0, s2 = 0.0;
        for (size_t i = 0; i < valid; i++) { s += ts[i]; s2 += ts[i]*ts[i]; }
        t_mean = s / valid;
        double var = (valid > 1) ? (s2 / valid - t_mean * t_mean) : 0.0;
        if (var < 0.0) var = 0.0;
        t_std = sqrt(var);
        p50 = ts[(size_t)(0.50 * (valid - 1))];
        p95 = ts[(size_t)(0.95 * (valid - 1))];
        p99 = ts[(size_t)(0.99 * (valid - 1))];
    }

    for (size_t i = 0; i < n_files; i++) free(files[i]);
    free(files); free(pids); free(ts);

    /* ---- relatório ---- */
    printf("\n=== Resultado (%s) ===\n", cfg.name);
    printf("  workers=%d   warmup=%zu (só timing)   "
           "métricas em %zu imgs (0 puladas entre as válidas)\n",
           n_workers, n_warmup_done, n_with_metrics);
    printf("  medição=%zu   puladas=%zu\n",
           n_measured, n_skipped);
    if (cfg.kind == NET_FASTSCNN)
        printf("  upsample: %s\n", cfg.bilinear ? "BILINEAR" : "nearest");

    printf("\n[MÉTRICAS GLOBAIS — agregado por pixel, TODAS as imagens]\n");
    printf("  IoU_pipe = %.4f   IoU_bg = %.4f   mIoU = %.4f\n",
           iou_pipe_glob, iou_bg_glob, miou_glob);

    printf("\n[MÉTRICAS PER-IMAGE — média imagem-a-imagem, TODAS as imagens]\n");
    printf("  IoU_pipe = %.4f   IoU_bg = %.4f   mIoU = %.4f  (n=%zu)\n",
           iou_pipe_mean, iou_bg_mean, miou_mean, n_with_metrics);

    printf("\n[PIPE — precisão/recall/dice]\n");
    printf("  Dice = %.4f   Prec = %.4f   Rec = %.4f\n", dice, prec, rec);

    printf("\n[CONFUSÃO]\n");
    printf("  TP=%ld  FP=%ld  TN=%ld  FN=%ld\n", tp, fp, tn, fn);

    printf("\n[THROUGHPUT]\n");
    printf("  FPS_total = %.2f  (n_measured/wall_total, inclui setup+warmup)\n",
           fps_total);
    printf("  FPS_meas  = %.2f  (n_measured/wall_meas, só fase medida)\n",
           fps_meas);

    printf("\n[CPU / RAM]\n");
    printf("  CPU_worker_medio = %.1f%%   CPU_agregado = %.1f%%   "
           "RAM_pico_worker = %.1f MB\n",
           mean_worker_cpu_pct, agg_cpu_pct, peak_max_kb / 1024.0);

    printf("\n[LATÊNCIA POR IMAGEM — inferência (pre+fwd+post), ms, só medição]\n");
    printf("  mean = %.2f   std = %.2f   min = %.2f   max = %.2f\n",
           t_mean, t_std, t_min, t_max);
    printf("  p50  = %.2f   p95 = %.2f   p99 = %.2f   (n=%zu)\n",
           p50, p95, p99, valid);

    printf("\n[BREAKDOWN POR ETAPA — média por imagem, ms, só medição]\n");
    if (ms_infer > 0.0) {
        printf("  load     = %7.2f  (%4.1f%%)\n", ms_load,
               100.0 * ms_load / ms_infer);
        printf("  pre      = %7.2f  (%4.1f%% do infer)\n", ms_pre,
               100.0 * ms_pre / ms_infer);
        printf("  forward  = %7.2f  (%4.1f%% do infer)\n", ms_fwd,
               100.0 * ms_fwd / ms_infer);
        printf("  post     = %7.2f  (%4.1f%% do infer)\n", ms_post,
               100.0 * ms_post / ms_infer);
    } else {
        printf("  (sem imagens na fase de medição)\n");
    }
    printf("  ---------------------------------------\n");
    printf("  infer    = %7.2f\n", ms_infer);
    printf("  gt       = %7.2f\n", ms_gt);
    printf("  metrics  = %7.2f\n", ms_metrics);
    printf("  save_png = %7.2f\n", ms_save);

    if (empty_gt > 0)
        printf("\n[GT VAZIO — inclui warmup; IoU=1.0 entra no mean per-image]\n"
               "  %ld imagens, %ld corretamente previstas vazias (%.1f%%)\n",
               empty_gt, empty_gt_ok,
               100.0 * (double)empty_gt_ok / (double)empty_gt);

    return rc;
}
