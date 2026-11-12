/* Focused runtime scheduling and QK1 arithmetic checks; compile with ASan/UBSan and -pthread. */
#include "faber.h"
#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <setjmp.h>

static bool fail_threads;
static jmp_buf trapped;

static int grid_test_create(pthread_t *thread, const pthread_attr_t *attr,
                            void *(*start)(void *), void *arg) {
    return fail_threads ? EAGAIN : pthread_create(thread, attr, start, arg);
}

static _Noreturn void grid_test_trap(const char *message) {
    assert(strcmp(message, "grid reduction worker creation failed") == 0);
    longjmp(trapped, 1);
}

#define pthread_create grid_test_create
#define faber_trap grid_test_trap
#include "faber_grid_reduce.h"
#undef faber_trap
#undef pthread_create

typedef struct {
    size_t length;
    atomic_uint *visits;
} grid_test_context;

static float term32(void *opaque, size_t index) {
    grid_test_context *ctx = opaque;
    assert(index < ctx->length);
    assert(atomic_fetch_add(&ctx->visits[index], 1) == 0);
    if (index == 0) return 100000000.0f;
    if (index + 1 == ctx->length) return -100000000.0f;
    return 1.0f;
}

static double term64(void *opaque, size_t index) {
    grid_test_context *ctx = opaque;
    assert(index < ctx->length);
    assert(atomic_fetch_add(&ctx->visits[index], 1) == 0);
    return index % 2 == 0 ? 2.0 : 0.5;
}

int main(void) {
    static const unsigned int workers[] = {1, 2, 3, 4, 8, 17};
    static const size_t lengths[] = {0, 1, 33, 1023, 1024, 1025, 2051};
    size_t w, n, i;
    for (w = 0; w < sizeof(workers) / sizeof(workers[0]); w++) {
        for (n = 0; n < sizeof(lengths) / sizeof(lengths[0]); n++) {
            size_t length = lengths[n];
            atomic_uint *visits = calloc(length == 0 ? 1 : length, sizeof(*visits));
            grid_test_context ctx = {length, visits};
            float expected = 0.0f;
            float sum;
            for (i = 0; i < length; i++) atomic_init(&visits[i], 0);
            /* Independent serial QK1 oracle, not the runtime's fold helper. */
            for (i = 0; i < length;) {
                size_t end = i + 1024;
                float block = 0.0f;
                bool first = true;
                if (end > length) end = length;
                for (; i < end; i++) {
                    float term = i == 0 ? 100000000.0f : (i + 1 == length ? -100000000.0f : 1.0f);
                    block = first ? term : block + term;
                    first = false;
                }
                expected = i <= 1024 ? block : expected + block;
            }
            sum = faber_grid_reduce_f32(term32, &ctx, (int64_t)length, false, workers[w]);
            assert(memcmp(&sum, &expected, sizeof(sum)) == 0);
            for (i = 0; i < length; i++) {
                assert(atomic_load(&visits[i]) == 1);
                atomic_store(&visits[i], 0);
            }
            assert(faber_grid_reduce_f64(term64, &ctx, (int64_t)length, true, workers[w]) ==
                   (length % 2 == 0 ? 1.0 : 2.0));
            for (i = 0; i < length; i++) assert(atomic_load(&visits[i]) == 1);
            free(visits);
        }
    }
    /* Resource exhaustion must refuse the launch, never silently serialize it. */
    if (setjmp(trapped) == 0) {
        atomic_uint visits[2051];
        grid_test_context ctx = {2051, visits};
        for (i = 0; i < 2051; i++) atomic_init(&visits[i], 0);
        fail_threads = true;
        (void)faber_grid_reduce_f32(term32, &ctx, 2051, false, 4);
        assert(false);
    }
    return 0;
}
