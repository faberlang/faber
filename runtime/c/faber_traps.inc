/* ------------------------------------------------------------------------ */
/* Traps                                                                    */
/* ------------------------------------------------------------------------ */

#include <setjmp.h>
#include <stdio.h>
#include <string.h>

/* Chunk traps are deferred until the launch joins. Frames are thread-local and
 * linked, so nested host launches catch their own traps without disturbing an
 * outer launch on the same worker. */
typedef struct faber_trap_frame {
    jmp_buf jump;
    struct faber_trap_frame *previous;
    volatile int trapped;
    volatile int exit_class;
    volatile size_t lane;
    char *volatile message;
} faber_trap_frame;

static _Thread_local faber_trap_frame *faber_current_trap_frame;

static inline void faber_trap_frame_push(faber_trap_frame *frame, size_t lane) {
    frame->previous = faber_current_trap_frame;
    frame->trapped = 0;
    frame->exit_class = EX_SOFTWARE;
    frame->lane = lane;
    frame->message = NULL;
    faber_current_trap_frame = frame;
}

static inline void faber_trap_frame_pop(faber_trap_frame *frame) {
    faber_current_trap_frame = frame->previous;
}

static inline void faber_trap_lane(size_t lane) {
    if (faber_current_trap_frame != NULL) faber_current_trap_frame->lane = lane;
}

/* Takes ownership of the message, including when propagating to an outer frame. */
static inline _Noreturn void faber_trap_owned(char *reason, int exit_class) {
    faber_trap_frame *frame = faber_current_trap_frame;
    if (frame != NULL) {
        frame->exit_class = exit_class;
        frame->message = reason;
        frame->trapped = 1;
        longjmp(frame->jump, 1);
    }
    fprintf(stderr, "error: %s\n", reason);
    free(reason);
    exit(exit_class);
}

static inline _Noreturn void faber_trap_class(const char *reason, int exit_class) {
    if (faber_current_trap_frame != NULL) {
        size_t length = strlen(reason) + 1;
        char *copy = malloc(length);
        if (copy == NULL) {
            fprintf(stderr, "error: out of memory\n");
            exit(EX_SOFTWARE);
        }
        memcpy(copy, reason, length);
        faber_trap_owned(copy, exit_class);
    }
    fprintf(stderr, "error: %s\n", reason);
    exit(exit_class);
}

static inline _Noreturn void faber_trap(const char *reason) {
    faber_trap_class(reason, EX_SOFTWARE);
}

/* Instants use the shared runtime's signed epoch-nanosecond carrier. Precision
 * is encoded separately at each emitted comparison, so the carrier remains
 * independent of the source-level `instans` marker. */
static inline _Noreturn void faber_instans_invalid(void) {
    faber_trap_class("text to instant conversion failed", EX_DATAERR);
}

static inline bool faber_instans_digits(const char *text, size_t start, size_t count, int *value) {
    int result = 0;
    for (size_t index = 0; index < count; index++) {
        unsigned char digit = (unsigned char)text[start + index];
        if (digit < (unsigned char)'0' || digit > (unsigned char)'9') return false;
        result = result * 10 + (int)(digit - (unsigned char)'0');
    }
    *value = result;
    return true;
}

static inline int64_t faber_instans_days_from_civil(int year, int month, int day) {
    int64_t adjusted_year = (int64_t)year - (month <= 2 ? 1 : 0);
    int64_t era = (adjusted_year >= 0 ? adjusted_year : adjusted_year - 399) / 400;
    int64_t year_of_era = adjusted_year - era * 400;
    int64_t shifted_month = (int64_t)month + (month > 2 ? -3 : 9);
    int64_t day_of_year = (153 * shifted_month + 2) / 5 + (int64_t)day - 1;
    int64_t day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    return era * 146097 + day_of_era - 719468;
}

static inline int64_t faber_instans_quantum(int precision) {
    switch (precision) {
        case 0: return INT64_C(1000000000);
        case 1: return INT64_C(1000000);
        case 2: return INT64_C(1000);
        case 3: return INT64_C(1);
        default: faber_trap("invalid instant precision");
    }
}

static inline int64_t faber_instans_truncate(int64_t nanos, int precision) {
    int64_t quantum = faber_instans_quantum(precision);
    faber_i128 quotient = (faber_i128)nanos / quantum;
    if (nanos % quantum < 0) quotient--;
    faber_i128 result = quotient * quantum;
    if (result < INT64_MIN || result > INT64_MAX) faber_instans_invalid();
    return (int64_t)result;
}

/* Parse the RFC3339 wire shape used by the other reference runtimes. */
static inline int64_t faber_instans_from_text(faber_text text, int precision) {
    size_t length = strlen(text);
    int year, month, day, hour, minute, second;
    if (length < 20 || text[4] != '-' || text[7] != '-' ||
        (text[10] != 'T' && text[10] != 't') || text[13] != ':' || text[16] != ':' ||
        !faber_instans_digits(text, 0, 4, &year) ||
        !faber_instans_digits(text, 5, 2, &month) ||
        !faber_instans_digits(text, 8, 2, &day) ||
        !faber_instans_digits(text, 11, 2, &hour) ||
        !faber_instans_digits(text, 14, 2, &minute) ||
        !faber_instans_digits(text, 17, 2, &second)) faber_instans_invalid();

    static const int month_days[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (month < 1 || month > 12 || hour > 23 || minute > 59 || second > 59) {
        faber_instans_invalid();
    }
    int max_day = month_days[month - 1];
    if (month == 2 && (year % 4 == 0 && (year % 100 != 0 || year % 400 == 0))) max_day++;
    if (day < 1 || day > max_day) faber_instans_invalid();

    size_t cursor = 19;
    int fraction = 0;
    if (cursor < length && text[cursor] == '.') {
        cursor++;
        size_t digits = 0;
        while (cursor < length && text[cursor] >= '0' && text[cursor] <= '9') {
            if (digits < 9) fraction = fraction * 10 + (text[cursor] - '0');
            digits++;
            cursor++;
        }
        if (digits == 0) faber_instans_invalid();
        while (digits < 9) {
            fraction *= 10;
            digits++;
        }
    }

    int offset_sign = 1, offset_hour = 0, offset_minute = 0;
    if (cursor < length && (text[cursor] == 'Z' || text[cursor] == 'z')) {
        cursor++;
    } else if (cursor < length && (text[cursor] == '+' || text[cursor] == '-')) {
        offset_sign = text[cursor] == '+' ? 1 : -1;
        cursor++;
        if (length - cursor < 2 || !faber_instans_digits(text, cursor, 2, &offset_hour)) {
            faber_instans_invalid();
        }
        cursor += 2;
        bool has_colon = cursor < length && text[cursor] == ':';
        if (has_colon) cursor++;
        if (length - cursor == 2) {
            if (!faber_instans_digits(text, cursor, 2, &offset_minute)) faber_instans_invalid();
            cursor += 2;
        } else if (length - cursor != 0 || has_colon) {
            faber_instans_invalid();
        }
        if (offset_hour > 23 || offset_minute > 59) faber_instans_invalid();
    } else {
        faber_instans_invalid();
    }
    if (cursor != length) faber_instans_invalid();

    int64_t seconds = faber_instans_days_from_civil(year, month, day) * INT64_C(86400);
    seconds += (int64_t)hour * INT64_C(3600) + (int64_t)minute * INT64_C(60) + second;
    seconds -= (int64_t)offset_sign * ((int64_t)offset_hour * INT64_C(3600) + (int64_t)offset_minute * INT64_C(60));
    faber_i128 nanos = (faber_i128)seconds * INT64_C(1000000000) + fraction;
    if (nanos < INT64_MIN || nanos > INT64_MAX) faber_instans_invalid();
    return faber_instans_truncate((int64_t)nanos, precision);
}


static inline bool faber_instans_try_from_text(faber_text text, int precision, int64_t *out) {
    size_t length = strlen(text);
    int year, month, day, hour, minute, second;
    if (length < 20 || text[4] != '-' || text[7] != '-' ||
        (text[10] != 'T' && text[10] != 't') || text[13] != ':' || text[16] != ':' ||
        !faber_instans_digits(text, 0, 4, &year) ||
        !faber_instans_digits(text, 5, 2, &month) ||
        !faber_instans_digits(text, 8, 2, &day) ||
        !faber_instans_digits(text, 11, 2, &hour) ||
        !faber_instans_digits(text, 14, 2, &minute) ||
        !faber_instans_digits(text, 17, 2, &second)) return false;

    static const int month_days[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (month < 1 || month > 12 || hour > 23 || minute > 59 || second > 59) {
        return false;
    }
    int max_day = month_days[month - 1];
    if (month == 2 && (year % 4 == 0 && (year % 100 != 0 || year % 400 == 0))) max_day++;
    if (day < 1 || day > max_day) return false;

    size_t cursor = 19;
    int fraction = 0;
    if (cursor < length && text[cursor] == '.') {
        cursor++;
        size_t digits = 0;
        while (cursor < length && text[cursor] >= '0' && text[cursor] <= '9') {
            if (digits < 9) fraction = fraction * 10 + (text[cursor] - '0');
            digits++;
            cursor++;
        }
        if (digits == 0) return false;
        while (digits < 9) {
            fraction *= 10;
            digits++;
        }
    }

    int offset_sign = 1, offset_hour = 0, offset_minute = 0;
    if (cursor < length && (text[cursor] == 'Z' || text[cursor] == 'z')) {
        cursor++;
    } else if (cursor < length && (text[cursor] == '+' || text[cursor] == '-')) {
        offset_sign = text[cursor] == '+' ? 1 : -1;
        cursor++;
        if (length - cursor < 2 || !faber_instans_digits(text, cursor, 2, &offset_hour)) {
            return false;
        }
        cursor += 2;
        bool has_colon = cursor < length && text[cursor] == ':';
        if (has_colon) cursor++;
        if (length - cursor == 2) {
            if (!faber_instans_digits(text, cursor, 2, &offset_minute)) return false;
            cursor += 2;
        } else if (length - cursor != 0 || has_colon) {
            return false;
        }
        if (offset_hour > 23 || offset_minute > 59) return false;
    } else {
        return false;
    }
    if (cursor != length) return false;

    int64_t seconds = faber_instans_days_from_civil(year, month, day) * INT64_C(86400);
    seconds += (int64_t)hour * INT64_C(3600) + (int64_t)minute * INT64_C(60) + second;
    seconds -= (int64_t)offset_sign * ((int64_t)offset_hour * INT64_C(3600) + (int64_t)offset_minute * INT64_C(60));
    faber_i128 nanos = (faber_i128)seconds * INT64_C(1000000000) + fraction;
    if (nanos < INT64_MIN || nanos > INT64_MAX) return false;
    *out = faber_instans_truncate((int64_t)nanos, precision);
    return true;
}

static inline int faber_instans_compare(int64_t left, int left_precision,
                                        int64_t right, int right_precision) {
    int precision = left_precision < right_precision ? left_precision : right_precision;
    int64_t quantum = faber_instans_quantum(precision);
    int64_t left_bucket = left / quantum;
    int64_t right_bucket = right / quantum;
    if (left % quantum < 0) left_bucket--;
    if (right % quantum < 0) right_bucket--;
    return left_bucket < right_bucket ? -1 : left_bucket > right_bucket ? 1 : 0;
}

static inline _Noreturn void faber_abort_class(const char *reason, int exit_class) {
    fprintf(stderr, "abort: %s\n", reason);
    exit(exit_class);
}

/* The caller supplies fault-specific classes when it carries the shared fault table. */
static inline _Noreturn void faber_abort(const char *reason) {
    faber_abort_class(reason, EX_SOFTWARE);
}

/* Decimal text of an exact value into a caller buffer of at least 41 bytes
 * (39 digits, a sign and the terminator). */
static inline const char *faber_i128_text(faber_i128 value, char *buffer) {
    char *cursor = buffer + 40;
    faber_u128 magnitude = value < 0 ? -(faber_u128)value : (faber_u128)value;
    *cursor = '\0';
    do {
        *--cursor = (char)('0' + (int)(magnitude % 10));
        magnitude /= 10;
    } while (magnitude != 0);
    if (value < 0) {
        *--cursor = '-';
    }
    return cursor;
}
