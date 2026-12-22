/* Runs the d64 library harness (tests/decimal.rs `write_gpu_vectors`) on a CUDA
 * device and writes `results.bin` for `check_gpu_results`.
 *
 *   gcc -O1 -I$CUDA_HOME/include decimal_driver.c -L$CUDA_HOME/lib64/stubs \
 *       -lcuda -o decimal_driver
 *   ./decimal_driver <dir>
 *
 * <dir> holds module.ptx, inputs.bin (u32 count, then count 24-byte decimals
 * a, then count 24-byte decimals b) and operations.txt (one name per line).
 */
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(call)                                                          \
    do {                                                                     \
        CUresult r = (call);                                                 \
        if (r != CUDA_SUCCESS) {                                             \
            const char *m = "?";                                             \
            cuGetErrorString(r, &m);                                         \
            fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #call, m); \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

static char *slurp(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc(n + 1);
    if (fread(buf, 1, n, f) != (size_t)n) { perror("read"); exit(1); }
    buf[n] = 0;
    fclose(f);
    if (len) *len = n;
    return buf;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: decimal_driver <dir>\n"); return 2; }
    char path[4096];
    snprintf(path, sizeof path, "%s/module.ptx", argv[1]);
    char *ptx = slurp(path, NULL);
    snprintf(path, sizeof path, "%s/inputs.bin", argv[1]);
    size_t in_len;
    char *inputs = slurp(path, &in_len);
    unsigned count;
    memcpy(&count, inputs, 4);
    snprintf(path, sizeof path, "%s/operations.txt", argv[1]);
    char *ops = slurp(path, NULL);

    CHECK(cuInit(0));
    CUdevice dev;
    CHECK(cuDeviceGet(&dev, 0));
    CUcontext ctx;
    /* The primary context: cuCtxCreate's signature changed in CUDA 13. */
    CHECK(cuDevicePrimaryCtxRetain(&ctx, dev));
    CHECK(cuCtxSetCurrent(ctx));

    char log[1 << 16] = {0};
    CUjit_option opts[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
    void *vals[] = {log, (void *)(size_t)sizeof log};
    CUmodule mod;
    CUresult lr = cuModuleLoadDataEx(&mod, ptx, 2, opts, vals);
    if (lr != CUDA_SUCCESS) {
        fprintf(stderr, "module load failed: %s\n", log);
        return 1;
    }

    size_t bytes = (size_t)count * 24;
    CUdeviceptr da, db, dout;
    CHECK(cuMemAlloc(&da, bytes));
    CHECK(cuMemAlloc(&db, bytes));
    CHECK(cuMemAlloc(&dout, bytes));
    CHECK(cuMemcpyHtoD(da, inputs + 4, bytes));
    CHECK(cuMemcpyHtoD(db, inputs + 4 + bytes, bytes));

    snprintf(path, sizeof path, "%s/results.bin", argv[1]);
    FILE *out = fopen(path, "wb");
    char *line = strtok(ops, "\n");
    char *result = malloc(bytes);
    while (line) {
        char name[128];
        snprintf(name, sizeof name, "t_%s", line);
        CUfunction fn;
        CHECK(cuModuleGetFunction(&fn, mod, name));
        CHECK(cuMemsetD8(dout, 0, bytes));
        unsigned n = count;
        void *args[] = {&da, &db, &dout, &n};
        CHECK(cuLaunchKernel(fn, (count + 63) / 64, 1, 1, 64, 1, 1, 0, NULL, args, NULL));
        CHECK(cuCtxSynchronize());
        CHECK(cuMemcpyDtoH(result, dout, bytes));
        fwrite(result, 1, bytes, out);
        line = strtok(NULL, "\n");
    }
    fclose(out);
    printf("ran %u records\n", count);
    return 0;
}
