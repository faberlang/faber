/* Foreign ABI call extracted from emitters-rs/isa/tests/m1_3b_ops.rs.
 * The Faber test owns all result checks. */
#include <stdint.h>

typedef float v4f32 __attribute__((vector_size(16)));
typedef struct { v4f32 v; int32_t tag; } VecPair;
typedef VecPair (*VecFn)(v4f32, int32_t);
typedef VecPair (*BridgeFn)(void *, v4f32, int32_t);
extern VecFn m13_vec_target_ptr(void);

void m13_call_vec(void *bridge, void *out) {
    v4f32 in = { 1.0f, 2.0f, 3.0f, 4.0f };
    *(VecPair *)out = ((BridgeFn)bridge)((void *)m13_vec_target_ptr(), in, 7);
}
