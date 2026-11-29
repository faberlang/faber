/* Exercise the production host checkpoint path without the exact-chunk override. */
#include "faber.h"
#include "faber_lane_launch.h"
#include <assert.h>
#include <stdatomic.h>
#include <time.h>

typedef struct host_test_state {
    atomic_int seen[256];
    atomic_int calls;
    atomic_int dispatched;
    atomic_size_t first_hi;
    int slow;
} host_test_state;

static void host_test_chunk(void *opaque, faber_arena *arena, size_t lo, size_t hi) {
    host_test_state *state = opaque;
    (void)arena;
    atomic_fetch_add(&state->calls, 1);
    if (lo == 0) atomic_store(&state->first_hi, hi);
    if (lo >= 64) atomic_fetch_add(&state->dispatched, 1);
    if (state->slow && lo == 0) {
        struct timespec delay = {0, 10000000};
        nanosleep(&delay, NULL);
    }
    for (size_t i = lo; i < hi; i++) atomic_fetch_add(&state->seen[i], 1);
}

int main(void) {
    host_test_state state = {0};
    faber_host_lane_launch(0, 4, 1, &state, NULL, host_test_chunk);
    assert(atomic_load(&state.calls) == 0);
    faber_host_lane_launch(256, 1, 1, &state, NULL, host_test_chunk);
    assert(atomic_load(&state.calls) == 3); /* [0,64), [64,128), [128,256) */
    assert(atomic_load(&state.first_hi) == 64);
    for (size_t i = 0; i < 256; i++) assert(atomic_load(&state.seen[i]) == 1);
    for (size_t i = 0; i < 256; i++) atomic_store(&state.seen[i], 0);
    atomic_store(&state.calls, 0);
    faber_host_lane_launch(256, 1, 100, &state, NULL, host_test_chunk);
    assert(atomic_load(&state.calls) == 3);
    assert(atomic_load(&state.first_hi) == 100);
    for (size_t i = 0; i < 256; i++) assert(atomic_load(&state.seen[i]) == 1);
    for (size_t i = 0; i < 256; i++) atomic_store(&state.seen[i], 0);
    atomic_store(&state.calls, 0);
    atomic_store(&state.dispatched, 0);
    state.slow = 1;
    faber_host_lane_launch(256, 4, 1, &state, NULL, host_test_chunk);
    assert(atomic_load(&state.calls) > 2);
    assert(atomic_load(&state.dispatched) > 1);
    for (size_t i = 0; i < 256; i++) assert(atomic_load(&state.seen[i]) == 1);
    assert(faber_host_lane_remaining_estimate(UINT64_MAX, 2, 2) == UINT64_MAX / 2);
    assert(faber_host_lane_remaining_estimate(1, 1, 0) == UINT64_MAX);
    return 0;
}
