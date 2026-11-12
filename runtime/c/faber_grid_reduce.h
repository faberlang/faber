/* Canonical QK1 grid fold: one worker dispatch evaluates terms and folds each fixed
 * 1,024-lane block left-to-right, then the caller folds partials in block order.
 * No per-lane buffer, second team, shared arena, or worker-dependent arithmetic order.
 * Only read-only, non-failable callbacks are admitted by the emitter. */
#ifndef FABER_GRID_REDUCE_H
#define FABER_GRID_REDUCE_H
#include <pthread.h>
#include <stdatomic.h>

#define FABER_GRID_REDUCE(NAME, TYPE)                                                                \
    typedef struct faber_grid_reduce_##NAME##_work {                                                 \
        TYPE (*term)(void *, size_t);                                                                \
        void *context;                                                                               \
        TYPE *partials;                                                                              \
        size_t length;                                                                               \
        size_t blocks;                                                                               \
        atomic_size_t next;                                                                          \
        bool product;                                                                                \
    } faber_grid_reduce_##NAME##_work;                                                               \
    static inline __attribute__((unused)) void *faber_grid_reduce_##NAME##_worker(void *opaque) {    \
        faber_grid_reduce_##NAME##_work *work = opaque;                                              \
        size_t block;                                                                                \
        while ((block = atomic_fetch_add_explicit(&work->next, 1,                                    \
                                                   memory_order_relaxed)) < work->blocks) {          \
            size_t start = block * 1024;                                                             \
            size_t end = start + 1024;                                                               \
            size_t index;                                                                            \
            TYPE value;                                                                              \
            if (end > work->length) end = work->length;                                              \
            value = work->term(work->context, start);                                                \
            for (index = start + 1; index < end; index++) {                                          \
                TYPE term = work->term(work->context, index);                                        \
                value = work->product ? (TYPE)(value * term)                                         \
                                      : (TYPE)(value + term);                                        \
            }                                                                                        \
            work->partials[block] = value;                                                           \
        }                                                                                            \
        return NULL;                                                                                 \
    }                                                                                                \
    static inline __attribute__((unused)) TYPE faber_grid_reduce_##NAME(                             \
        TYPE (*term)(void *, size_t), void *context, int64_t length, bool product, unsigned int requested_workers) { \
        size_t count;                                                                                \
        size_t blocks;                                                                               \
        size_t worker_count;                                                                         \
        size_t created = 0;                                                                          \
        size_t index;                                                                                \
        TYPE result;                                                                                 \
        bool first = true;                                                                           \
        TYPE *partials;                                                                              \
        pthread_t *threads;                                                                          \
        faber_grid_reduce_##NAME##_work work;                                                        \
        if (length < 0 || term == NULL) {                                                            \
            faber_trap("grid reduction invalid term callback");                                      \
        }                                                                                            \
        if (length == 0) return product ? (TYPE)1.0 : (TYPE)0.0;                                     \
        count = (size_t)length;                                                                      \
        blocks = count / 1024 + (count % 1024 != 0);                                                 \
        if (blocks > SIZE_MAX / sizeof(TYPE)) faber_trap("out of memory");                           \
        partials = malloc(blocks * sizeof(TYPE));                                                    \
        if (partials == NULL) faber_trap("out of memory");                                           \
        worker_count = requested_workers == 0 ? 1 : (size_t)requested_workers;                       \
        if (worker_count > blocks) worker_count = blocks;                                            \
        threads = worker_count > 1 ? malloc((worker_count - 1) * sizeof(pthread_t)) : NULL;          \
        if (worker_count > 1 && threads == NULL) {                                                   \
            free(partials);                                                                          \
            faber_trap("out of memory");                                                             \
        }                                                                                            \
        work.term = term;                                                                            \
        work.context = context;                                                                      \
        work.partials = partials;                                                                    \
        work.length = count;                                                                         \
        work.blocks = blocks;                                                                        \
        work.product = product;                                                                      \
        atomic_init(&work.next, 0);                                                                  \
        for (index = 0; index + 1 < worker_count; index++) {                                         \
            if (pthread_create(&threads[index], NULL,                                                \
                               faber_grid_reduce_##NAME##_worker, &work) != 0) {                     \
                break;                                                                               \
            }                                                                                        \
            created++;                                                                               \
        }                                                                                            \
        if (created + 1 != worker_count) {                                                           \
            for (index = 0; index < created; index++) {                                              \
                if (pthread_join(threads[index], NULL) != 0) {                                       \
                    faber_trap("grid reduction worker join failed");                                 \
                }                                                                                    \
            }                                                                                        \
            free(threads);                                                                           \
            free(partials);                                                                          \
            faber_trap("grid reduction worker creation failed");                                     \
        }                                                                                            \
        (void)faber_grid_reduce_##NAME##_worker(&work);                                              \
        for (index = 0; index < created; index++) {                                                  \
            if (pthread_join(threads[index], NULL) != 0) {                                           \
                free(threads);                                                                       \
                free(partials);                                                                      \
                faber_trap("grid reduction worker join failed");                                     \
            }                                                                                        \
        }                                                                                            \
        free(threads);                                                                               \
        result = product ? (TYPE)1.0 : (TYPE)0.0;                                                    \
        for (index = 0; index < blocks; index++) {                                                   \
            result = first ? partials[index]                                                         \
                           : (product ? (TYPE)(result * partials[index])                             \
                                      : (TYPE)(result + partials[index]));                           \
            first = false;                                                                           \
        }                                                                                            \
        free(partials);                                                                              \
        return result;                                                                               \
    }

FABER_GRID_REDUCE(f32, float)
FABER_GRID_REDUCE(f64, double)

#undef FABER_GRID_REDUCE

#endif
