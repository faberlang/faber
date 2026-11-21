#ifndef FABER_REGEX_H
#define FABER_REGEX_H

#include <locale.h>
#include <regex.h>

/* Regex values retain the Faber pattern and flags, with the scanner lowering
   the portable dialect subset to POSIX extended regex syntax. Matching and
   global replacement are provided by the same POSIX regex implementation. */

typedef struct faber_regex {
    const char *pattern;
    const char *flags;
    const char *translated;
    const char *error;
    unsigned options;
} faber_regex;

enum {
    FABER_REGEX_CASE_INSENSITIVE = 1u,
    FABER_REGEX_MULTILINE = 2u,
    FABER_REGEX_DOTALL = 4u,
    FABER_REGEX_VERBOSE = 8u
};

static inline const char *faber_regex_copy(faber_arena *arena, const char *source,
                                           size_t length) {
    char *copy = faber_alloc(arena, faber_collection_size_add(length, 1));
    memcpy(copy, source, length);
    copy[length] = '\0';
    return copy;
}

static inline bool faber_regex_space(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

static inline bool faber_regex_append(char *out, size_t capacity, size_t *used,
                                      const char *text, size_t length) {
    if (*used >= capacity || length > capacity - *used - 1) {
        return false;
    }
    memcpy(out + *used, text, length);
    *used += length;
    out[*used] = '\0';
    return true;
}

static inline bool faber_regex_append_byte(char *out, size_t capacity, size_t *used,
                                           unsigned char byte) {
    const char value = (char)byte;
    return faber_regex_append(out, capacity, used, &value, 1);
}

static inline bool faber_regex_hex(unsigned char c, unsigned *value) {
    if (c >= '0' && c <= '9') {
        *value = (unsigned)(c - '0');
        return true;
    }
    if (c >= 'a' && c <= 'f') {
        *value = (unsigned)(c - 'a') + 10u;
        return true;
    }
    if (c >= 'A' && c <= 'F') {
        *value = (unsigned)(c - 'A') + 10u;
        return true;
    }
    return false;
}

static inline bool faber_regex_append_codepoint(char *out, size_t capacity, size_t *used,
                                                unsigned cp) {
    if (cp == 0 || cp > 0x10ffffu || (cp >= 0xd800u && cp <= 0xdfffu)) {
        return false;
    }
    if (cp <= 0x7fu) {
        return faber_regex_append_byte(out, capacity, used, (unsigned char)cp);
    }
    if (cp <= 0x7ffu) {
        return faber_regex_append_byte(out, capacity, used, (unsigned char)(0xc0u | (cp >> 6))) &&
               faber_regex_append_byte(out, capacity, used, (unsigned char)(0x80u | (cp & 0x3fu)));
    }
    if (cp <= 0xffffu) {
        return faber_regex_append_byte(out, capacity, used, (unsigned char)(0xe0u | (cp >> 12))) &&
               faber_regex_append_byte(out, capacity, used, (unsigned char)(0x80u | ((cp >> 6) & 0x3fu))) &&
               faber_regex_append_byte(out, capacity, used, (unsigned char)(0x80u | (cp & 0x3fu)));
    }
    return faber_regex_append_byte(out, capacity, used, (unsigned char)(0xf0u | (cp >> 18))) &&
           faber_regex_append_byte(out, capacity, used, (unsigned char)(0x80u | ((cp >> 12) & 0x3fu))) &&
           faber_regex_append_byte(out, capacity, used, (unsigned char)(0x80u | ((cp >> 6) & 0x3fu))) &&
           faber_regex_append_byte(out, capacity, used, (unsigned char)(0x80u | (cp & 0x3fu)));
}

/* Translate one escape. The caller advances *index past the backslash. */
static inline bool faber_regex_escape(const char *pattern, size_t length,
                                      size_t *index, char *out, size_t capacity, size_t *used,
                                      bool in_class, const char **error) {
    unsigned char c;
    size_t i = *index;
    if (i >= length) {
        *error = "incomplete escape sequence";
        return false;
    }
    c = (unsigned char)pattern[i++];
    *index = i;
    switch (c) {
    case 'd':
        if (in_class) return faber_regex_append(out, capacity, used, "0-9", 3);
        return faber_regex_append(out, capacity, used, "[0-9]", 5);
    case 'D':
        if (in_class) { *error = "negative shorthand in character class"; return false; }
        return faber_regex_append(out, capacity, used, "[^0-9]", 6);
    case 'w':
        if (in_class) return faber_regex_append(out, capacity, used, "A-Za-z0-9_", 10);
        return faber_regex_append(out, capacity, used, "[A-Za-z0-9_]", 12);
    case 'W':
        if (in_class) { *error = "negative shorthand in character class"; return false; }
        return faber_regex_append(out, capacity, used, "[^A-Za-z0-9_]", 13);
    case 's':
        if (in_class) return faber_regex_append(out, capacity, used, "[:space:]", 9);
        return faber_regex_append(out, capacity, used, "[[:space:]]", 11);
    case 'S':
        if (in_class) { *error = "negative shorthand in character class"; return false; }
        return faber_regex_append(out, capacity, used, "[^[:space:]]", 12);
    case 'A':
        if (in_class) { *error = "assertion inside a character class"; return false; }
        return faber_regex_append_byte(out, capacity, used, '^');
    case 'z':
        if (in_class) { *error = "assertion inside a character class"; return false; }
        return faber_regex_append_byte(out, capacity, used, '$');
    case 'b':
        if (in_class) return faber_regex_append_byte(out, capacity, used, 8);
        *error = "word boundaries are not supported by the C matcher dialect";
        return false;
    case 'B': case 'p': case 'P': case 'k': case 'u': case 'U':
        *error = (c == 'p' || c == 'P') ? "Unicode properties are not supported by the C matcher dialect" :
                 (c == 'k' ? "backreference: backreferences are not supported" : "unsupported regex escape");
        return false;
    case 'n': return faber_regex_append_byte(out, capacity, used, '\n');
    case 'r': return faber_regex_append_byte(out, capacity, used, '\r');
    case 't': return faber_regex_append_byte(out, capacity, used, '\t');
    case 'f': return faber_regex_append_byte(out, capacity, used, '\f');
    case 'v': return faber_regex_append_byte(out, capacity, used, '\v');
    case 'a': return faber_regex_append_byte(out, capacity, used, '\a');
    case 'x': {
        unsigned cp = 0, digit;
        size_t count = 0;
        bool braced = i < length && pattern[i] == '{';
        if (braced) ++i;
        while (i < length && (braced ? pattern[i] != '}' : count < 2)) {
            if (!faber_regex_hex((unsigned char)pattern[i], &digit) || count == 6) {
                *error = "invalid hexadecimal escape";
                return false;
            }
            cp = cp * 16u + digit;
            ++i;
            ++count;
        }
        if (count == 0 || (!braced && count != 2) || (braced && (i >= length || pattern[i] != '}'))) {
            *error = "invalid hexadecimal escape";
            return false;
        }
        if (braced) ++i;
        if (!faber_regex_append_codepoint(out, capacity, used, cp)) {
            *error = "invalid code point escape";
            return false;
        }
        *index = i;
        return true;
    }
    default:
        if (c >= '0' && c <= '9') {
            *error = "backreference: backreferences are not supported";
            return false;
        }
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) {
            *error = "unrecognized escape sequence";
            return false;
        }
        if (!faber_regex_append_byte(out, capacity, used, '\\')) return false;
        if (!faber_regex_append_byte(out, capacity, used, c)) return false;
        *index = i;
        return true;
    }
}

static inline bool faber_regex_posix_name(const char *pattern, size_t start, size_t end) {
    static const char *const names[] = {
        "alnum", "alpha", "ascii", "blank", "cntrl", "digit", "graph",
        "lower", "print", "punct", "space", "upper", "word", "xdigit"
    };
    size_t n, i;
    if (end > start && pattern[start] == '^') ++start;
    n = end - start;
    for (i = 0; i < sizeof names / sizeof names[0]; ++i) {
        if (strlen(names[i]) == n && memcmp(pattern + start, names[i], n) == 0) return true;
    }
    return false;
}

/* Validate a counted repetition and return the first byte after its closing brace. */
static inline bool faber_regex_counted_repeat(const char *pattern, size_t length, size_t start,
                                              size_t *end, const char **error) {
    size_t i = start + 1;
    unsigned lower = 0, upper = 0;
    bool lower_over_limit = false, upper_over_limit = false;
    bool has_comma = false, has_upper = false;

    while (i < length && pattern[i] >= '0' && pattern[i] <= '9') {
        unsigned digit = (unsigned)(pattern[i++] - '0');
        if (lower > 100u || lower * 10u + digit > 1000u) {
            lower_over_limit = true;
        } else {
            lower = lower * 10u + digit;
        }
    }
    if (i == start + 1) goto invalid;
    if (i < length && pattern[i] == ',') {
        ++i;
        has_comma = true;
        if (i < length && pattern[i] >= '0' && pattern[i] <= '9') {
            has_upper = true;
            while (i < length && pattern[i] >= '0' && pattern[i] <= '9') {
                unsigned digit = (unsigned)(pattern[i++] - '0');
                if (upper > 100u || upper * 10u + digit > 1000u) {
                    upper_over_limit = true;
                } else {
                    upper = upper * 10u + digit;
                }
            }
        }
    }
    if (i >= length || pattern[i] != '}' || lower_over_limit || upper_over_limit ||
        (has_comma && has_upper && upper < lower)) {
        goto invalid;
    }
    *end = i + 1;
    return true;

invalid:
    *error = "syntax: invalid counted repetition";
    return false;
}

typedef struct faber_regex_alt_frame {
    size_t branch_start;
    size_t seen_start;
    size_t seen_count;
} faber_regex_alt_frame;

/* Return a mandatory, plain ASCII first byte only when the branch prefix is
   simple enough to prove POSIX and ordered alternatives agree. */
static inline bool faber_regex_alt_first(const char *pattern, size_t start, size_t end,
                                         bool verbose, unsigned char *first) {
    size_t atom = start, after_atom;
    unsigned char c;
    if (start >= end) return false;
    if (pattern[atom] == '(') {
        size_t content;
        if (atom + 2 < end && pattern[atom + 1] == '?' && pattern[atom + 2] == ':') {
            content = atom + 3;
        } else if (atom + 3 < end && pattern[atom + 1] == '?' &&
                   pattern[atom + 2] == 'P' && pattern[atom + 3] == '<') {
            content = atom + 4;
            while (content < end && pattern[content] != '>') ++content;
            if (content == end) return false;
            ++content;
        } else if (atom + 2 < end && pattern[atom + 1] == '?' && pattern[atom + 2] == '<') {
            content = atom + 3;
            while (content < end && pattern[content] != '>') ++content;
            if (content == end) return false;
            ++content;
        } else {
            content = atom + 1;
        }
        if (content + 1 >= end || pattern[content + 1] != ')' ||
            (unsigned char)pattern[content] >= 0x80) return false;
        c = (unsigned char)pattern[content];
        if (c == '\\' || c == '.' || c == '^' || c == '$' || c == '|' || c == '?' ||
            c == '*' || c == '+' || c == '(' || c == ')' || c == '[' || c == ']' ||
            c == '{' || c == '}' || (verbose && (c == '#' || faber_regex_space(c)))) {
            return false;
        }
        after_atom = content + 2;
        if (after_atom < end &&
            (pattern[after_atom] == '*' || pattern[after_atom] == '?' ||
             pattern[after_atom] == '{')) return false;
    } else {
        c = (unsigned char)pattern[atom];
        if (c >= 0x80 || c == '\\' || c == '.' || c == '^' || c == '$' || c == '|' ||
            c == '?' || c == '*' || c == '+' || c == '(' || c == ')' || c == '[' ||
            c == ']' || c == '{' || c == '}' ||
            (verbose && (c == '#' || faber_regex_space(c)))) return false;
        after_atom = atom + 1;
        if (after_atom < end &&
            (pattern[after_atom] == '*' || pattern[after_atom] == '?' ||
             pattern[after_atom] == '{')) return false;
    }
    *first = c;
    return true;
}

static inline bool faber_regex_alt_finish(const char *pattern, size_t end,
                                          faber_regex_alt_frame *frame,
                                          unsigned char *seen_bytes) {
    unsigned char first;
    size_t index;
    if (frame->seen_count == 0) return true;
    if (!faber_regex_alt_first(pattern, frame->branch_start, end, false, &first)) return false;
    for (index = 0; index < frame->seen_count; ++index) {
        if (seen_bytes[frame->seen_start + index] == first) return false;
    }
    return true;
}

/* Scanner for the supported dialect subset. `translated` is a NUL-terminated
   POSIX-ERE spelling consumed by the matching helpers below. */
static inline const char *faber_regex_scan(faber_arena *arena, const char *pattern,
                                           const char *flags, unsigned *options,
                                           const char **error) {
    size_t n = strlen(pattern), flag_length = strlen(flags), i = 0, used = 0, depth = 0;
    size_t capacity = faber_collection_size_add(faber_collection_size_mul(n, 16), 32);
    size_t stack_count = faber_collection_size_add(n, 1);
    char *out = faber_alloc(arena, capacity);
    unsigned *flag_stack = faber_alloc(
        arena, faber_collection_size_mul(stack_count, sizeof *flag_stack));
    unsigned bits = 0;
    bool in_class = false, first_class = false, verbose, dotall;
    bool repeatable = false, repeated = false, lazy_repeat = false;
    out[0] = '\0';
    *error = NULL;
    for (i = 0; i < flag_length; ++i) {
        unsigned flag;
        switch (flags[i]) {
        case 'i': flag = FABER_REGEX_CASE_INSENSITIVE; break;
        case 'm': flag = FABER_REGEX_MULTILINE; break;
        case 's': flag = FABER_REGEX_DOTALL; break;
        case 'x': flag = FABER_REGEX_VERBOSE; break;
        default: *error = "unsupported_flag: unsupported regex flag"; return NULL;
        }
        if ((bits & flag) != 0) { *error = "duplicate regex flag"; return NULL; }
        bits |= flag;
    }
    i = 0;
    while (i < n) {
        unsigned char c = (unsigned char)pattern[i];
        verbose = (bits & FABER_REGEX_VERBOSE) != 0;
        dotall = (bits & FABER_REGEX_DOTALL) != 0;
        if (verbose && faber_regex_space(c)) { ++i; continue; }
        if (verbose && c == '#') {
            while (i < n && pattern[i] != '\n') ++i;
            continue;
        }
        if (in_class) {
            if (c == ']' && !first_class) {
                if (!faber_regex_append_byte(out, capacity, &used, c)) goto too_long;
                in_class = false;
                repeatable = true;
                repeated = false;
                lazy_repeat = false;
                ++i;
                continue;
            }
            first_class = false;
            if (pattern[i] == '[' && i + 1 < n && pattern[i + 1] == ':') {
                size_t end = i + 2;
                while (end + 1 < n && !(pattern[end] == ':' && pattern[end + 1] == ']')) ++end;
                if (end + 1 >= n || !faber_regex_posix_name(pattern, i + 2, end)) {
                    *error = "unknown or unclosed POSIX class";
                    return NULL;
                }
                if (!faber_regex_append(out, capacity, &used, pattern + i, end + 2 - i)) goto too_long;
                i = end + 2;
                continue;
            }
            if (c == '[') { *error = "nested character classes are not supported"; return NULL; }
            if ((c == '&' || c == '-' || c == '~') && i + 1 < n && pattern[i + 1] == (char)c) {
                *error = "character class set operations are not supported";
                return NULL;
            }
            if (c == '\\') {
                ++i;
                if (!faber_regex_escape(pattern, n, &i, out, capacity, &used, true, error)) {
                    if (*error == NULL) *error = "regex translation buffer overflow";
                    return NULL;
                }
                continue;
            }
            if (!faber_regex_append_byte(out, capacity, &used, c)) goto too_long;
            ++i;
            continue;
        }
        if (c == '[') {
            in_class = true;
            first_class = true;
            repeatable = false;
            repeated = false;
            lazy_repeat = false;
            if (!faber_regex_append_byte(out, capacity, &used, c)) goto too_long;
            ++i;
            if (i < n && pattern[i] == '^') {
                if (!faber_regex_append_byte(out, capacity, &used, '^')) goto too_long;
                ++i;
            }
            continue;
        }
        if (c == '\\') {
            ++i;
            if (!faber_regex_escape(pattern, n, &i, out, capacity, &used, false, error)) {
                if (*error == NULL) *error = "regex translation buffer overflow";
                return NULL;
            }
            repeatable = true;
            repeated = false;
            lazy_repeat = false;
            continue;
        }
        if (c == '(') {
            if (i + 1 < n && pattern[i + 1] == '?') {
                if (i + 2 < n && pattern[i + 2] == ':') {
                    flag_stack[depth++] = bits;
                    repeatable = false;
                    repeated = false;
                    lazy_repeat = false;
                    if (!faber_regex_append_byte(out, capacity, &used, '(')) goto too_long;
                    i += 3;
                    continue;
                }
                if (i + 2 < n && (pattern[i + 2] == '=' || pattern[i + 2] == '!')) {
                    *error = "lookahead: lookahead is not supported";
                    return NULL;
                }
                if (i + 2 < n && pattern[i + 2] == '<') {
                    size_t j = i + 3;
                    if (j < n && (pattern[j] == '=' || pattern[j] == '!')) {
                        *error = "lookbehind: lookbehind is not supported";
                        return NULL;
                    }
                    if (j >= n || !((pattern[j] >= 'A' && pattern[j] <= 'Z') ||
                                    (pattern[j] >= 'a' && pattern[j] <= 'z') ||
                                    pattern[j] == '_')) {
                        *error = "syntax: invalid named group";
                        return NULL;
                    }
                    ++j;
                    while (j < n && ((pattern[j] >= 'A' && pattern[j] <= 'Z') ||
                                     (pattern[j] >= 'a' && pattern[j] <= 'z') ||
                                     (pattern[j] >= '0' && pattern[j] <= '9') ||
                                     pattern[j] == '_')) {
                        ++j;
                    }
                    if (j >= n || pattern[j] != '>') {
                        *error = "syntax: unclosed named group";
                        return NULL;
                    }
                    flag_stack[depth++] = bits;
                    repeatable = false;
                    repeated = false;
                    lazy_repeat = false;
                    if (!faber_regex_append_byte(out, capacity, &used, '(')) goto too_long;
                    i = j + 1;
                    continue;
                }
                if (i + 2 < n && pattern[i + 2] == 'P') {
                    if (i + 3 < n && pattern[i + 3] == '>') {
                        *error = "recursion is not supported";
                        return NULL;
                    }
                    if (i + 3 < n && pattern[i + 3] == '=') {
                        *error = "backreference: named backreferences are not supported";
                        return NULL;
                    }
                    if (i + 3 < n && pattern[i + 3] == '<') {
                        size_t j = i + 4;
                        if (j >= n || !((pattern[j] >= 'A' && pattern[j] <= 'Z') ||
                                        (pattern[j] >= 'a' && pattern[j] <= 'z') ||
                                        pattern[j] == '_')) {
                            *error = "syntax: invalid named group";
                            return NULL;
                        }
                        ++j;
                        while (j < n && ((pattern[j] >= 'A' && pattern[j] <= 'Z') ||
                                         (pattern[j] >= 'a' && pattern[j] <= 'z') ||
                                         (pattern[j] >= '0' && pattern[j] <= '9') ||
                                         pattern[j] == '_')) {
                            ++j;
                        }
                        if (j >= n || pattern[j] != '>') {
                            *error = "syntax: unclosed named group";
                            return NULL;
                        }
                        flag_stack[depth++] = bits;
                        repeatable = false;
                        repeated = false;
                        lazy_repeat = false;
                        if (!faber_regex_append_byte(out, capacity, &used, '(')) goto too_long;
                        i = j + 1;
                        continue;
                    }
                    *error = "syntax: unsupported named group construct";
                    return NULL;
                }
                if (i + 2 < n && pattern[i + 2] == '>') {
                    *error = "atomic groups are not supported";
                    return NULL;
                }
                if (i + 2 < n && pattern[i + 2] == '(') {
                    *error = "conditional groups are not supported";
                    return NULL;
                }
                {
                    size_t j = i + 2;
                    unsigned local = bits, seen = 0;
                    bool negated = false, saw_flag = false, saw_flag_after_negation = false;
                    while (j < n && pattern[j] != ')' && pattern[j] != ':') {
                        unsigned flag;
                        if (pattern[j] == '-') {
                            if (negated) { *error = "repeated flag negation"; return NULL; }
                            negated = true;
                            ++j;
                            continue;
                        }
                        switch (pattern[j]) {
                        case 'i': flag = FABER_REGEX_CASE_INSENSITIVE; break;
                        case 'm': flag = FABER_REGEX_MULTILINE; break;
                        case 's': flag = FABER_REGEX_DOTALL; break;
                        case 'x': flag = FABER_REGEX_VERBOSE; break;
                        case 'R': *error = "recursion is not supported"; return NULL;
                        case 'u': case 'U': *error = "unsupported_flag: unsupported inline regex flag"; return NULL;
                        case '0': case '1': case '2': case '3': case '4':
                        case '5': case '6': case '7': case '8': case '9': case '&': case '+':
                            *error = "recursion is not supported";
                            return NULL;
                        default: *error = "unsupported_flag: unsupported inline regex flag"; return NULL;
                        }
                        if ((seen & flag) != 0) { *error = "duplicate inline regex flag"; return NULL; }
                        seen |= flag;
                        saw_flag = true;
                        if (negated) {
                            saw_flag_after_negation = true;
                            local &= ~flag;
                        } else {
                            local |= flag;
                        }
                        ++j;
                    }
                    if (!saw_flag || (negated && !saw_flag_after_negation) || j >= n) {
                        *error = "empty or unclosed inline flags";
                        return NULL;
                    }
                    if (pattern[j] == ')') {
                        bits = local;
                        i = j + 1;
                        continue;
                    }
                    /* Scoped flags lower to an ordinary group and restore the
                       prior options when that group's closing parenthesis arrives. */
                    flag_stack[depth++] = bits;
                    bits = local;
                    repeatable = false;
                    repeated = false;
                    lazy_repeat = false;
                    if (!faber_regex_append_byte(out, capacity, &used, '(')) goto too_long;
                    i = j + 1;
                    continue;
                }
            }
            flag_stack[depth++] = bits;
            repeatable = false;
            repeated = false;
            lazy_repeat = false;
            if (!faber_regex_append_byte(out, capacity, &used, '(')) goto too_long;
            ++i;
            continue;
        }
        if (c == '|') {
            if (!faber_regex_append_byte(out, capacity, &used, c)) goto too_long;
            repeatable = false;
            repeated = false;
            lazy_repeat = false;
            ++i;
            continue;
        }
        if (c == ')') {
            if (depth == 0) { *error = "unopened group"; return NULL; }
            bits = flag_stack[--depth];
            if (!faber_regex_append_byte(out, capacity, &used, ')')) goto too_long;
            repeatable = true;
            repeated = false;
            lazy_repeat = false;
            ++i;
            continue;
        }
        if (c == '.') {
            if (dotall) {
                if (!faber_regex_append_byte(out, capacity, &used, '.')) goto too_long;
            } else if (!faber_regex_append(out, capacity, &used, "[^\n]", 4)) goto too_long;
            repeatable = true;
            repeated = false;
            lazy_repeat = false;
            ++i;
            continue;
        }
        if (c == '*' || c == '+' || c == '?' || c == '{') {
            size_t repeat_end = i + 1;
            if (repeated && c == '+') {
                *error = "possessive: possessive quantifiers are not supported";
                return NULL;
            }
            if (repeated && c == '?' && !lazy_repeat) {
                if (!faber_regex_append_byte(out, capacity, &used, c)) goto too_long;
                lazy_repeat = true;
                ++i;
                continue;
            }
            if (!repeatable || repeated) {
                *error = "syntax: repetition operator has no repeatable atom";
                return NULL;
            }
            if (c == '{' &&
                !faber_regex_counted_repeat(pattern, n, i, &repeat_end, error)) {
                return NULL;
            }
            if (!faber_regex_append(out, capacity, &used, pattern + i, repeat_end - i)) {
                goto too_long;
            }
            i = repeat_end;
            repeated = true;
            lazy_repeat = false;
            continue;
        }
        if (c == '}') {
            *error = "syntax: unmatched repetition brace";
            return NULL;
        }
        if (c == '|' || c == '^' || c == '$') {
            if (!faber_regex_append_byte(out, capacity, &used, c)) goto too_long;
            repeatable = false;
            repeated = false;
            lazy_repeat = false;
            ++i;
            continue;
        }
        if (!faber_regex_append_byte(out, capacity, &used, c)) goto too_long;
        repeatable = true;
        repeated = false;
        lazy_repeat = false;
        ++i;
    }
    if (in_class) { *error = "unclosed character class"; return NULL; }
    if (depth != 0) { *error = "unclosed group"; return NULL; }
    *options = bits;
    return out;
too_long:
    *error = "regex translation buffer overflow";
    return NULL;
}

static inline faber_regex *faber_regex_literal(faber_arena *arena, const char *pattern,
                                                const char *flags) {
    const char *error = NULL;
    unsigned options = 0;
    const char *translated = faber_regex_scan(arena, pattern, flags, &options, &error);
    faber_regex *value = faber_alloc(arena, sizeof *value);
    size_t pattern_length = strlen(pattern), flags_length = strlen(flags);
    value->pattern = faber_regex_copy(arena, pattern, pattern_length);
    value->flags = faber_regex_copy(arena, flags, flags_length);
    value->translated = translated;
    /* Preserve a malformed literal as a value. The scanner's diagnosis stays
       with the carrier for a matcher, rather than rejecting a check-only use. */
    value->error = translated == NULL ? error : NULL;
    value->options = options;
    return value;
}

static inline const char *faber_regex_display(const faber_regex *value) {
    return value->pattern;
}

static inline faber_regex *faber_regex_from_text(faber_arena *arena, const char *pattern) {
    const char *error = NULL;
    unsigned options = 0;
    const char *translated = faber_regex_scan(arena, pattern, "", &options, &error);
    faber_regex *value;
    value = faber_alloc(arena, sizeof *value);
    value->pattern = faber_regex_copy(arena, pattern, strlen(pattern));
    value->flags = "";
    value->translated = translated;
    /* Retain scanner diagnostics until a matcher consumes the carrier. */
    value->error = translated == NULL ? error : NULL;
    value->options = options;
    return value;
}

static inline void faber_regex_init_locale(void) {
    static const char *const utf8_locales[] = {
        "C.UTF-8", "C.utf8", "en_US.UTF-8", "en_US.utf8", "UTF-8", NULL
    };
    const char *current = setlocale(LC_CTYPE, NULL);
    size_t index;
    if (current != NULL) {
        for (index = 0; utf8_locales[index] != NULL; ++index) {
            if (strcmp(current, utf8_locales[index]) == 0) return;
        }
    }
    for (index = 0; utf8_locales[index] != NULL; ++index) {
        if (setlocale(LC_CTYPE, utf8_locales[index]) != NULL) return;
    }
    faber_trap("UTF-8 locale unavailable");
}

/* POSIX ERE matching is the C engine for the scanner's portable subset. The
   match carrier is borrowed for the duration of a replacement callback. */
typedef struct faber_match {
    const char *input;
    const faber_regex *regex;
    regmatch_t *groups;
    size_t group_count;
} faber_match;

typedef faber_match *faber_elem_match;

/* find_all retains each match object in the result list; the pointed-to
   carriers and capture spans are arena-owned and remain valid with the list. */
FABER_LIST_FAMILY(match, faber_elem_match, NULL)

static inline faber_text faber_match_text(faber_arena *arena, const faber_match *match) {
    size_t start = (size_t)match->groups[0].rm_so;
    size_t end = (size_t)match->groups[0].rm_eo;
    return faber_text_make(arena, match->input + start, end - start,
                           faber_text_count_cps(match->input + start, end - start));
}

static inline int64_t faber_match_start(const faber_match *match) {
    return faber_text_count_cps(match->input, (size_t)match->groups[0].rm_so);
}

static inline int64_t faber_match_end(const faber_match *match) {
    return faber_text_count_cps(match->input, (size_t)match->groups[0].rm_eo);
}

/* Faber indexes only source captures; POSIX also numbers groups synthesized
   from noncapturing and scoped-flag groups by the scanner. */
static inline size_t faber_regex_capture_slot(faber_arena *arena, const faber_regex *regex,
                                               size_t capture_index, const char *name) {
    const char *pattern = regex->pattern;
    size_t length = strlen(pattern), i = 0, captures = 0, slots = 0;
    size_t depth = 0, stack_count = faber_collection_size_add(length, 1);
    unsigned bits = 0;
    unsigned *flag_stack = faber_alloc(
        arena, faber_collection_size_mul(stack_count, sizeof *flag_stack));
    bool in_class = false;
    for (i = 0; regex->flags[i] != '\0'; ++i) {
        switch (regex->flags[i]) {
        case 'i': bits |= FABER_REGEX_CASE_INSENSITIVE; break;
        case 'm': bits |= FABER_REGEX_MULTILINE; break;
        case 's': bits |= FABER_REGEX_DOTALL; break;
        case 'x': bits |= FABER_REGEX_VERBOSE; break;
        default: break; /* The scanner has already rejected unsupported flags. */
        }
    }
    i = 0;
    while (i < length) {
        if (pattern[i] == '\\') {
            i += i + 1 < length ? 2 : 1;
            continue;
        }
        if ((bits & FABER_REGEX_VERBOSE) != 0 && pattern[i] == '#') {
            while (i < length && pattern[i] != '\n') ++i;
            continue;
        }
        if (pattern[i] == '[') { in_class = true; ++i; continue; }
        if (pattern[i] == ']' && in_class) { in_class = false; ++i; continue; }
        if (in_class) { ++i; continue; }

        if (pattern[i] == ')') {
            if (depth != 0) bits = flag_stack[--depth];
            ++i;
            continue;
        }
        if (pattern[i] != '(') { ++i; continue; }

        if (i + 1 >= length || pattern[i + 1] != '?') {
            flag_stack[depth++] = bits;
            ++captures;
            ++slots;
            if (name == NULL && captures == capture_index) return slots;
            ++i;
            continue;
        }

        if (i + 2 < length && pattern[i + 2] == ':') {
            flag_stack[depth++] = bits;
            ++slots;
            i += 3;
            continue;
        }
        {
            size_t name_start = 0;
            if (i + 3 < length && pattern[i + 2] == 'P' && pattern[i + 3] == '<') {
                name_start = i + 4;
            } else if (i + 3 < length && pattern[i + 2] == '<' &&
                       pattern[i + 3] != '=' && pattern[i + 3] != '!') {
                name_start = i + 3;
            }
            if (name_start != 0) {
                size_t end = name_start;
                flag_stack[depth++] = bits;
                ++captures;
                ++slots;
                while (end < length && pattern[end] != '>') ++end;
                if (name != NULL && end < length && strlen(name) == end - name_start &&
                    memcmp(pattern + name_start, name, end - name_start) == 0) return slots;
                if (name == NULL && captures == capture_index) return slots;
                i = end < length ? end + 1 : length;
                continue;
            }
        }
        /* Inline flags without a colon change the current scope. Scoped flags
           lower to a POSIX capture and restore the previous options at ')'. */
        {
            size_t end = i + 2;
            unsigned local = bits;
            bool negated = false;
            while (end < length && pattern[end] != ')' && pattern[end] != ':') {
                unsigned flag;
                if (pattern[end] == '-') {
                    negated = true;
                    ++end;
                    continue;
                }
                switch (pattern[end]) {
                case 'i': flag = FABER_REGEX_CASE_INSENSITIVE; break;
                case 'm': flag = FABER_REGEX_MULTILINE; break;
                case 's': flag = FABER_REGEX_DOTALL; break;
                case 'x': flag = FABER_REGEX_VERBOSE; break;
                default: flag = 0; break;
                }
                if (negated) local &= ~flag;
                else local |= flag;
                ++end;
            }
            if (end < length && pattern[end] == ':') {
                flag_stack[depth++] = bits;
                bits = local;
                ++slots;
            } else {
                bits = local;
            }
            i = end < length ? end + 1 : length;
        }
    }
    return SIZE_MAX;
}

static inline faber_text faber_match_posix_group(faber_arena *arena,
                                                  const faber_match *match,
                                                  size_t slot) {
    regmatch_t group;
    size_t start, end;
    if (slot >= match->group_count) return NULL;
    group = match->groups[slot];
    if (group.rm_so < 0 || group.rm_eo < group.rm_so) return NULL;
    start = (size_t)group.rm_so;
    end = (size_t)group.rm_eo;
    return faber_text_make(arena, match->input + start, end - start,
                           faber_text_count_cps(match->input + start, end - start));
}

static inline faber_text faber_match_group(faber_arena *arena, const faber_match *match,
                                            int64_t index) {
    size_t slot;
    if (index < 0) return NULL;
    if (index == 0) return faber_match_posix_group(arena, match, 0);
    slot = faber_regex_capture_slot(arena, match->regex, (size_t)index, NULL);
    if (slot == SIZE_MAX) return NULL;
    return faber_match_posix_group(arena, match, slot);
}

static inline size_t faber_regex_named_group(faber_arena *arena, const faber_regex *regex,
                                              const char *name) {
    return faber_regex_capture_slot(arena, regex, 0, name);
}

static inline faber_text faber_match_named(faber_arena *arena, const faber_regex *regex,
                                            const faber_match *match, const char *name) {
    size_t slot = faber_regex_named_group(arena, regex, name);
    if (slot == SIZE_MAX) return NULL;
    return faber_match_posix_group(arena, match, slot);
}

typedef struct faber_regex_builder {
    char *bytes;
    size_t length;
    size_t capacity;
} faber_regex_builder;

static inline void faber_regex_builder_append(faber_regex_builder *builder,
                                               const char *bytes, size_t length) {
    size_t needed = faber_collection_size_add(builder->length, length);
    if (needed > builder->capacity) {
        size_t capacity = builder->capacity == 0 ? 64 : builder->capacity;
        char *grown;
        while (capacity < needed) {
            if (capacity > SIZE_MAX / 2) { capacity = needed; break; }
            capacity *= 2;
        }
        grown = realloc(builder->bytes, capacity);
        if (grown == NULL) faber_trap("out of memory");
        builder->bytes = grown;
        builder->capacity = capacity;
    }
    if (length != 0) memcpy(builder->bytes + builder->length, bytes, length);
    builder->length = needed;
}

static inline void faber_regex_builder_match(faber_regex_builder *builder,
                                              const char *input, size_t start, size_t end) {
    faber_regex_builder_append(builder, input + start, end - start);
}

static inline void faber_regex_validate(const faber_regex *value) {
    if (value == NULL) faber_trap("regex matcher received no regex");
    if (value->error != NULL || value->translated == NULL) faber_trap("regex syntax error");
}

static inline regex_t faber_regex_compile(const faber_regex *value) {
    regex_t compiled;
    int flags = REG_EXTENDED;
    const char *pattern;
    int result;
    faber_regex_init_locale();
    faber_regex_validate(value);
    if ((value->options & FABER_REGEX_CASE_INSENSITIVE) != 0) flags |= REG_ICASE;
    if ((value->options & FABER_REGEX_MULTILINE) != 0) flags |= REG_NEWLINE;
    /* POSIX ERE rejects an empty pattern; an empty capture has the same zero-width match. */
    pattern = value->translated[0] == '\0' ? "()" : value->translated;
    result = regcomp(&compiled, pattern, flags);
    if (result != 0) faber_trap("regex syntax error");
    return compiled;
}

typedef struct faber_regex_variants {
    char **items;
    size_t count;
    size_t capacity;
} faber_regex_variants;

/* POSIX finds can be used directly when source order cannot change the
   selected alternative or a lazy quantifier changes the preferred length. */
static inline bool faber_regex_needs_ordered(const char *pattern, unsigned options) {
    size_t length = strlen(pattern), depth = 0, used = 0, index;
    faber_regex_alt_frame *frames = malloc(
        faber_collection_size_mul(length + 1, sizeof *frames));
    unsigned char *seen = malloc(length + 1);
    bool in_class = false, first_class = false;
    bool ordered = false;
    if (frames == NULL || seen == NULL) {
        free(frames); free(seen);
        faber_trap("regex matcher allocation failed");
    }
    frames[0] = (faber_regex_alt_frame){0, 0, 0};
    for (index = 0; index < length; ++index) {
        unsigned char c = (unsigned char)pattern[index];
        if (c == '\\') { if (index + 1 < length) ++index; continue; }
        if ((c == '*' || c == '+' || c == '?' || c == '}') &&
            index + 1 < length && pattern[index + 1] == '?') {
            ordered = true;
            break;
        }
        if (in_class) {
            if (c == ']' && !first_class) in_class = false;
            first_class = false;
            continue;
        }
        if (c == '[') { in_class = true; first_class = true; continue; }
        if (c == '(') {
            frames[depth + 1] = (faber_regex_alt_frame){index + 1, used, 0};
            ++depth;
            continue;
        }
        if (c == '|') {
            unsigned char first;
            faber_regex_alt_frame *frame = &frames[depth];
            if ((options & (FABER_REGEX_CASE_INSENSITIVE | FABER_REGEX_VERBOSE)) != 0 ||
                !faber_regex_alt_first(pattern, frame->branch_start, index, false, &first)) {
                ordered = true;
                break;
            }
            for (size_t seen_index = 0; seen_index < frame->seen_count; ++seen_index) {
                if (seen[frame->seen_start + seen_index] == first) {
                    ordered = true;
                    break;
                }
            }
            if (ordered) break;
            seen[used++] = first;
            ++frame->seen_count;
            frame->branch_start = index + 1;
            continue;
        }
        if (c == ')') {
            if (depth == 0) continue;
            if (!faber_regex_alt_finish(pattern, index, &frames[depth], seen)) {
                ordered = true;
                break;
            }
            used = frames[depth].seen_start;
            --depth;
        }
    }
    if (!ordered && !faber_regex_alt_finish(pattern, length, &frames[0], seen)) {
        ordered = true;
    }
    free(frames); free(seen);
    return ordered;
}

static inline void faber_regex_variants_push(faber_regex_variants *variants, char *item) {
    char **grown;
    size_t capacity;
    if (variants->count >= 256) {
        free(item);
        faber_trap("ordered regex has too many alternative branches");
    }
    if (variants->count == variants->capacity) {
        capacity = variants->capacity == 0 ? 8 : variants->capacity * 2;
        grown = realloc(variants->items, faber_collection_size_mul(capacity, sizeof *grown));
        if (grown == NULL) {
            free(item);
            faber_trap("regex matcher allocation failed");
        }
        variants->items = grown;
        variants->capacity = capacity;
    }
    variants->items[variants->count++] = item;
}

static inline char *faber_regex_copy_heap(const char *text, size_t length) {
    char *copy = malloc(faber_collection_size_add(length, 1));
    if (copy == NULL) faber_trap("regex matcher allocation failed");
    if (length != 0) memcpy(copy, text, length);
    copy[length] = '\0';
    return copy;
}

static inline size_t faber_regex_capture_count(const char *pattern) {
    size_t count = 0;
    bool in_class = false, first_class = false;
    for (size_t index = 0; pattern[index] != '\0'; ++index) {
        unsigned char c = (unsigned char)pattern[index];
        if (c == '\\') { if (pattern[index + 1] != '\0') ++index; continue; }
        if (in_class) {
            if (c == ']' && !first_class) in_class = false;
            first_class = false;
            continue;
        }
        if (c == '[') { in_class = true; first_class = true; continue; }
        if (c == '(') ++count;
    }
    return count;
}

/* Captures closed before the first priority choice belong to the common
   prefix. Greedy choices there precede a later alternative, but a lazy
   quantifier is itself a priority choice and must retain variant order. */
static inline size_t faber_regex_prefix_capture_count(const char *pattern) {
    size_t length = strlen(pattern);
    size_t *opens = malloc(faber_collection_size_mul(length + 1, sizeof *opens));
    size_t depth = 0, captures = 0;
    bool in_class = false, first_class = false;
    if (opens == NULL) faber_trap("regex matcher allocation failed");
    for (size_t index = 0; index < length; ++index) {
        unsigned char c = (unsigned char)pattern[index];
        if (c == '\\') { if (index + 1 < length) ++index; continue; }
        if (in_class) {
            if (c == ']' && !first_class) in_class = false;
            first_class = false;
            continue;
        }
        if (c == '[') { in_class = true; first_class = true; continue; }
        if ((c == '*' || c == '+' || c == '?' || c == '}') &&
            index + 1 < length && pattern[index + 1] == '?') {
            size_t prefix = depth == 0 ? captures : opens[0] - 1;
            free(opens);
            return prefix;
        }
        if (c == '(') opens[depth++] = ++captures;
        else if (c == ')' && depth != 0) --depth;
        else if (c == '|') {
            size_t prefix = depth == 0 ? captures : opens[0] - 1;
            free(opens);
            return prefix;
        }
    }
    free(opens);
    return 0;
}

static inline bool faber_regex_prefix_capture_better(const regmatch_t *candidate,
                                                       const regmatch_t *best,
                                                       size_t prefix_count) {
    for (size_t group = 1; group <= prefix_count; ++group) {
        bool candidate_matched = candidate[group].rm_so >= 0;
        bool best_matched = best[group].rm_so >= 0;
        size_t candidate_length, best_length;
        if (candidate_matched != best_matched) return candidate_matched;
        if (!candidate_matched) continue;
        candidate_length = (size_t)(candidate[group].rm_eo - candidate[group].rm_so);
        best_length = (size_t)(best[group].rm_eo - best[group].rm_so);
        if (candidate_length != best_length) return candidate_length > best_length;
        if (candidate[group].rm_so != best[group].rm_so) {
            return candidate[group].rm_so < best[group].rm_so;
        }
    }
    return false;
}

/* Recursively expand ordered alternatives and lazy repetitions. This keeps
   every group wrapper in place so capture numbering survives. Unsupported
   repeated alternations and very long lazy searches are refused explicitly. */
static inline bool faber_regex_expand_variants(const char *pattern, size_t recursion,
                                                size_t max_repeat,
                                                faber_regex_variants *variants) {
    size_t length = strlen(pattern), depth = 0, index, first_bar = SIZE_MAX;
    size_t first_lazy = SIZE_MAX;
    size_t *opens = malloc(faber_collection_size_mul(length + 1, sizeof *opens));
    size_t scope_start, scope_end, scope_open = SIZE_MAX, branch_start;
    size_t nested = 0;
    bool in_class = false, first_class = false;
    if (recursion > length + 1) { free(opens); return false; }
    if (opens == NULL) faber_trap("regex matcher allocation failed");
    for (index = 0; index < length; ++index) {
        unsigned char c = (unsigned char)pattern[index];
        if (c == '\\') { if (index + 1 < length) ++index; continue; }
        if (in_class) {
            if (c == ']' && !first_class) in_class = false;
            first_class = false;
            continue;
        }
        if (c == '[') { in_class = true; first_class = true; continue; }
        if ((c == '*' || c == '+' || c == '?' || c == '}') &&
            index + 1 < length && pattern[index + 1] == '?') {
            first_lazy = index;
            break;
        }
        if (c == '(') { opens[depth++] = index; continue; }
        if (c == ')' && depth != 0) { --depth; continue; }
        if (c == '|') {
            first_bar = index;
            if (depth != 0) scope_open = opens[depth - 1];
            break;
        }
    }
    if (first_lazy != SIZE_MAX) {
        size_t quant_start = first_lazy, quant_end = first_lazy + 2;
        size_t minimum = 0, maximum = max_repeat;
        if (pattern[first_lazy] == '+') minimum = 1;
        else if (pattern[first_lazy] == '?') maximum = maximum == 0 ? 0 : 1;
        else if (pattern[first_lazy] == '}') {
            size_t cursor;
            size_t upper = 0;
            bool has_upper = false;
            quant_start = first_lazy;
            while (quant_start != 0 && pattern[quant_start] != '{') --quant_start;
            if (pattern[quant_start] != '{') { free(opens); return false; }
            cursor = quant_start + 1;
            while (cursor < first_lazy && pattern[cursor] >= '0' && pattern[cursor] <= '9') {
                minimum = minimum * 10 + (size_t)(pattern[cursor] - '0');
                ++cursor;
            }
            if (cursor < first_lazy && pattern[cursor] == ',') {
                ++cursor;
                while (cursor < first_lazy && pattern[cursor] >= '0' && pattern[cursor] <= '9') {
                    upper = upper * 10 + (size_t)(pattern[cursor] - '0');
                    has_upper = true;
                    ++cursor;
                }
                if (has_upper && upper < maximum) maximum = upper;
            } else {
                maximum = minimum;
            }
        }
        if (maximum > max_repeat) maximum = max_repeat;
        if (maximum > 255) { free(opens); return false; }
        free(opens);
        for (size_t count = minimum; count <= maximum; ++count) {
            char repetition[16];
            int written = snprintf(repetition, sizeof repetition, "{%zu}", count);
            size_t replacement_length;
            size_t candidate_length;
            char *candidate;
            faber_regex_variants branches = {0};
            if (written < 0 || (size_t)written >= sizeof repetition) {
                faber_trap("regex matcher allocation failed");
            }
            replacement_length = (size_t)written;
            candidate_length = quant_start + replacement_length + length - quant_end;
            candidate = malloc(faber_collection_size_add(candidate_length, 1));
            if (candidate == NULL) faber_trap("regex matcher allocation failed");
            memcpy(candidate, pattern, quant_start);
            memcpy(candidate + quant_start, repetition, replacement_length);
            memcpy(candidate + quant_start + replacement_length, pattern + quant_end,
                   length - quant_end);
            candidate[candidate_length] = '\0';
            if (!faber_regex_expand_variants(candidate, recursion + 1, max_repeat, &branches)) {
                free(candidate);
                for (size_t branch = 0; branch < branches.count; ++branch) free(branches.items[branch]);
                free(branches.items);
                return false;
            }
            free(candidate);
            for (size_t branch = 0; branch < branches.count; ++branch) {
                faber_regex_variants_push(variants, branches.items[branch]);
            }
            free(branches.items);
            if (count == SIZE_MAX) break;
        }
        return true;
    }
    if (first_bar == SIZE_MAX) {
        free(opens);
        faber_regex_variants_push(variants, faber_regex_copy_heap(pattern, length));
        return true;
    }
    if (scope_open == SIZE_MAX) {
        scope_start = 0;
        scope_end = length;
    } else {
        size_t level = 1;
        scope_start = scope_open + 1;
        for (index = scope_open + 1; index < length; ++index) {
            unsigned char c = (unsigned char)pattern[index];
            if (c == '\\') { if (index + 1 < length) ++index; continue; }
            if (in_class) {
                if (c == ']' && !first_class) in_class = false;
                first_class = false;
                continue;
            }
            if (c == '[') { in_class = true; first_class = true; continue; }
            if (c == '(') ++level;
            else if (c == ')' && --level == 0) break;
        }
        if (index == length) { free(opens); return false; }
        scope_end = index;
        if (scope_end + 1 < length &&
            (pattern[scope_end + 1] == '*' || pattern[scope_end + 1] == '+' ||
             pattern[scope_end + 1] == '?' || pattern[scope_end + 1] == '{')) {
            free(opens);
            return false;
        }
    }
    free(opens);

    branch_start = scope_start;
    nested = 0;
    in_class = false;
    first_class = false;
    for (index = scope_start; index <= scope_end; ++index) {
        unsigned char c = index == scope_end ? '\0' : (unsigned char)pattern[index];
        if (index < scope_end && c == '\\') { if (index + 1 < scope_end) ++index; continue; }
        if (index < scope_end && in_class) {
            if (c == ']' && !first_class) in_class = false;
            first_class = false;
            continue;
        }
        if (index < scope_end && c == '[') { in_class = true; first_class = true; continue; }
        if (index < scope_end && c == '(') { ++nested; continue; }
        if (index < scope_end && c == ')') { if (nested != 0) --nested; continue; }
        if (index == scope_end || (c == '|' && nested == 0)) {
            size_t branch_length = index - branch_start;
            size_t prefix_length = scope_start;
            size_t suffix_length = length - scope_end;
            size_t candidate_length = prefix_length + branch_length + suffix_length;
            char *candidate = malloc(faber_collection_size_add(candidate_length, 1));
            if (candidate == NULL) faber_trap("regex matcher allocation failed");
            memcpy(candidate, pattern, prefix_length);
            memcpy(candidate + prefix_length, pattern + branch_start, branch_length);
            memcpy(candidate + prefix_length + branch_length, pattern + scope_end, suffix_length);
            candidate[candidate_length] = '\0';
            faber_regex_variants branches = {0};
            if (!faber_regex_expand_variants(candidate, recursion + 1, max_repeat, &branches)) {
                free(candidate);
                for (size_t branch = 0; branch < branches.count; ++branch) free(branches.items[branch]);
                free(branches.items);
                return false;
            }
            free(candidate);
            for (size_t branch = 0; branch < branches.count; ++branch) {
                faber_regex_variants_push(variants, branches.items[branch]);
            }
            free(branches.items);
            branch_start = index + 1;
        }
    }
    return true;
}

static inline void faber_regex_variants_free(faber_regex_variants *variants) {
    for (size_t index = 0; index < variants->count; ++index) free(variants->items[index]);
    free(variants->items);
}

static inline regex_t faber_regex_compile_posix(const faber_regex *value) {
    faber_regex_validate(value);
    if (faber_regex_needs_ordered(value->translated, value->options)) {
        faber_trap("regex selection semantics are unsupported for this operation");
    }
    return faber_regex_compile(value);
}

static inline bool faber_regex_matches(const faber_regex *value, const char *text) {
    regex_t compiled = faber_regex_compile(value);
    int status = regexec(&compiled, text, 0, NULL, 0);
    regfree(&compiled);
    if (status == 0) return true;
    if (status == REG_NOMATCH) return false;
    faber_trap("regex matcher failed");
}

static inline faber_match *faber_regex_find(faber_arena *arena, const faber_regex *value,
                                            faber_text text) {
    regex_t compiled;
    size_t group_count;
    regmatch_t *groups;
    faber_regex_validate(value);
    if (!faber_regex_needs_ordered(value->translated, value->options)) {
        compiled = faber_regex_compile(value);
        group_count = value->translated[0] == '\0' ? 1 : compiled.re_nsub + 1;
        groups = faber_alloc(arena, faber_collection_size_mul(group_count, sizeof *groups));
        {
            int status = regexec(&compiled, text, group_count, groups, 0);
            regfree(&compiled);
            if (status == REG_NOMATCH) return NULL;
            if (status != 0 || groups[0].rm_so < 0 || groups[0].rm_eo < groups[0].rm_so) {
                faber_trap("regex matcher failed");
            }
        }
        {
            faber_match *found = faber_alloc(arena, sizeof *found);
            found->input = text;
            found->regex = value;
            found->groups = groups;
            found->group_count = group_count;
            return found;
        }
    }
    {
        faber_regex_variants variants = {0};
        size_t expected_groups = value->translated[0] == '\0'
                                     ? 1
                                     : faber_regex_capture_count(value->translated) + 1;
        size_t prefix_capture_count = faber_regex_prefix_capture_count(value->translated);
        regmatch_t *trial;
        regmatch_t *best;
        size_t earliest = SIZE_MAX;
        bool have_best = false;
        faber_match *found;
        if (!faber_regex_expand_variants(value->translated, 0, strlen(text), &variants)) {
            faber_regex_variants_free(&variants);
            faber_trap("ordered alternatives in this regex shape are unsupported");
        }
        trial = malloc(faber_collection_size_mul(expected_groups, sizeof *trial));
        best = malloc(faber_collection_size_mul(expected_groups, sizeof *best));
        if (trial == NULL || best == NULL) {
            free(trial); free(best); faber_regex_variants_free(&variants);
            faber_trap("regex matcher allocation failed");
        }
        for (size_t candidate = 0; candidate < variants.count; ++candidate) {
            faber_regex branch = *value;
            int status;
            branch.translated = variants.items[candidate];
            compiled = faber_regex_compile(&branch);
            group_count = branch.translated[0] == '\0' ? 1 : compiled.re_nsub + 1;
            if (group_count != expected_groups) {
                regfree(&compiled);
                free(trial); free(best); faber_regex_variants_free(&variants);
                faber_trap("ordered alternatives change capture numbering in this regex");
            }
            status = regexec(&compiled, text, group_count, trial, 0);
            regfree(&compiled);
            if (status == REG_NOMATCH) continue;
            if (status != 0 || trial[0].rm_so < 0 || trial[0].rm_eo < trial[0].rm_so) {
                free(trial); free(best); faber_regex_variants_free(&variants);
                faber_trap("regex matcher failed");
            }
            if (!have_best || (size_t)trial[0].rm_so < earliest ||
                ((size_t)trial[0].rm_so == earliest &&
                 faber_regex_prefix_capture_better(trial, best, prefix_capture_count))) {
                memcpy(best, trial, faber_collection_size_mul(group_count, sizeof *best));
                earliest = (size_t)trial[0].rm_so;
                have_best = true;
            }
        }
        faber_regex_variants_free(&variants);
        free(trial);
        if (!have_best) { free(best); return NULL; }
        groups = faber_alloc(arena, faber_collection_size_mul(expected_groups, sizeof *groups));
        memcpy(groups, best, faber_collection_size_mul(expected_groups, sizeof *groups));
        free(best);
        found = faber_alloc(arena, sizeof *found);
        found->input = text;
        found->regex = value;
        found->groups = groups;
        found->group_count = expected_groups;
        return found;
    }
}

static inline int faber_regex_exec_at(const regex_t *compiled, const char *text,
                                      size_t start, size_t length, size_t group_count,
                                      regmatch_t *groups) {
#ifdef REG_STARTEND
    if (start > length || length > (size_t)INT64_MAX) {
        faber_trap("regex text is too long for the C matcher");
    }
    groups[0].rm_so = (regoff_t)start;
    groups[0].rm_eo = (regoff_t)length;
    return regexec(compiled, text, group_count, groups,
                   REG_STARTEND | (start == 0 ? 0 : REG_NOTBOL));
#else
    size_t remaining;
    char *suffix;
    int status;
    size_t index;
    if (start > length) return REG_NOMATCH;
    remaining = length - start;
    suffix = malloc(remaining + 1);
    if (suffix == NULL) faber_trap("regex matcher allocation failed");
    memcpy(suffix, text + start, remaining);
    suffix[remaining] = '\0';
    status = regexec(compiled, suffix, group_count, groups, start == 0 ? 0 : REG_NOTBOL);
    free(suffix);
    if (status == 0) {
        for (index = 0; index < group_count; ++index) {
            if (groups[index].rm_so >= 0) {
                groups[index].rm_so += (regoff_t)start;
                groups[index].rm_eo += (regoff_t)start;
            }
        }
    }
    return status;
#endif
}

static inline size_t faber_regex_next_codepoint(const char *text, size_t at, size_t length) {
    unsigned char first = (unsigned char)text[at];
    size_t width = first < 0x80 ? 1 :
                   (first & 0xe0) == 0xc0 ? 2 :
                   (first & 0xf0) == 0xe0 ? 3 :
                   (first & 0xf8) == 0xf0 ? 4 : 1;
    return width <= length - at ? at + width : length;
}

static inline bool faber_regex_utf8_boundary(const char *text, size_t at, size_t length) {
    return at == 0 || at == length ||
           (((unsigned char)text[at] & 0xc0u) != 0x80u);
}

static inline bool faber_regex_utf8_groups(const char *text, size_t length,
                                            size_t group_count, const regmatch_t *groups) {
    size_t index;
    for (index = 0; index < group_count; ++index) {
        regoff_t from = groups[index].rm_so;
        regoff_t to = groups[index].rm_eo;
        if (from < 0 && to < 0) continue;
        if (from < 0 || to < from || (uintmax_t)to > (uintmax_t)length ||
            !faber_regex_utf8_boundary(text, (size_t)from, length) ||
            !faber_regex_utf8_boundary(text, (size_t)to, length)) {
            return false;
        }
    }
    return true;
}

/* Retain every non-overlapping match and its captures in arena-owned storage.
   Empty matches at the end of a preceding non-empty match are skipped. */
static inline faber_list_match *faber_regex_find_all(faber_arena *arena,
                                                       const faber_regex *value,
                                                       faber_text text) {
    regex_t compiled = faber_regex_compile_posix(value);
    size_t group_count = value->translated[0] == '\0' ? 1 : compiled.re_nsub + 1;
    size_t group_bytes = faber_collection_size_mul(group_count, sizeof(regmatch_t));
    regmatch_t *groups = malloc(group_bytes);
    size_t length = strlen(text), search = 0, previous_nonempty_end = SIZE_MAX;
    faber_list_match *matches = faber_list_match_new(arena, 0);
    if (groups == NULL) {
        regfree(&compiled);
        faber_trap("regex matcher allocation failed");
    }
    while (search <= length) {
        size_t start, end;
        int status = faber_regex_exec_at(&compiled, text, search, length, group_count, groups);
        if (status == REG_NOMATCH) break;
        if (status != 0 || groups[0].rm_so < 0 || groups[0].rm_eo < groups[0].rm_so) {
            free(groups);
            regfree(&compiled);
            faber_trap("regex matcher failed");
        }
        start = (size_t)groups[0].rm_so;
        end = (size_t)groups[0].rm_eo;
        if (start < search || end > length) {
            free(groups);
            regfree(&compiled);
            faber_trap("regex matcher returned an invalid span");
        }
        if (!faber_regex_utf8_groups(text, length, group_count, groups)) {
            if (start == length) break;
            search = faber_regex_next_codepoint(text, start, length);
            continue;
        }
        if (start == end && start == previous_nonempty_end) {
            if (start == length) break;
            search = faber_regex_next_codepoint(text, start, length);
            continue;
        }
        {
            faber_match *match = faber_alloc(arena, sizeof *match);
            match->input = text;
            match->regex = value;
            match->groups = faber_alloc(arena, group_bytes);
            memcpy(match->groups, groups, group_bytes);
            match->group_count = group_count;
            faber_list_match_push(arena, matches, match);
        }
        if (start == end) {
            previous_nonempty_end = SIZE_MAX;
            if (end == length) break;
            search = faber_regex_next_codepoint(text, end, length);
        } else {
            previous_nonempty_end = end;
            search = end;
        }
    }
    free(groups);
    regfree(&compiled);
    return matches;
}

/* Split keeps edge and adjacent empty pieces, ignores capture groups, and treats
   empty matches as separators only once per Unicode scalar boundary. */
static inline faber_list_text *faber_regex_split(faber_arena *arena,
                                                  const faber_regex *value,
                                                  faber_text text) {
    regex_t compiled = faber_regex_compile_posix(value);
    faber_list_text *pieces = faber_list_text_new(arena, 0);
    size_t length = strlen(text), search = 0, last = 0;
    size_t previous_nonempty_end = SIZE_MAX;
    regmatch_t match;
    while (search <= length) {
        size_t start, end;
        int status = faber_regex_exec_at(&compiled, text, search, length, 1, &match);
        if (status == REG_NOMATCH) break;
        if (status != 0 || match.rm_so < 0 || match.rm_eo < match.rm_so) {
            regfree(&compiled);
            faber_trap("regex matcher failed");
        }
        start = (size_t)match.rm_so;
        end = (size_t)match.rm_eo;
        if (start < search || end > length) {
            regfree(&compiled);
            faber_trap("regex matcher returned an invalid span");
        }
        if (start == end && start == previous_nonempty_end) {
            if (start == length) break;
            search = faber_regex_next_codepoint(text, start, length);
            continue;
        }
        faber_list_text_push(arena, pieces,
                             faber_text_copy(arena, text + last, start - last));
        last = end;
        if (start == end) {
            previous_nonempty_end = SIZE_MAX;
            if (end == length) break;
            search = faber_regex_next_codepoint(text, end, length);
        } else {
            previous_nonempty_end = end;
            search = end;
        }
    }
    regfree(&compiled);
    faber_list_text_push(arena, pieces,
                         faber_text_copy(arena, text + last, length - last));
    return pieces;
}

static inline faber_text faber_regex_replace(faber_arena *arena, const faber_regex *value,
                                              faber_text input, faber_text replacement) {
    regex_t compiled = faber_regex_compile_posix(value);
    size_t group_count = value->translated[0] == '\0' ? 1 : compiled.re_nsub + 1;
    regmatch_t *groups = malloc(faber_collection_size_mul(group_count, sizeof *groups));
    size_t length = strlen(input), search = 0, last = 0;
    bool previous_nonempty = false;
    faber_regex_builder output = {0};
    if (groups == NULL) { regfree(&compiled); faber_trap("out of memory"); }
    for (;;) {
        int eflags = search > 0 ? REG_NOTBOL : 0;
        int result = regexec(&compiled, input + search, group_count, groups, eflags);
        size_t start, end;
        if (result == REG_NOMATCH) break;
        if (result != 0 || groups[0].rm_so < 0) {
            free(groups); free(output.bytes); regfree(&compiled);
            faber_trap("regex matcher failed");
        }
        start = search + (size_t)groups[0].rm_so;
        end = search + (size_t)groups[0].rm_eo;
        if (start == end && previous_nonempty) {
            if (start == length) break;
            search = start + faber_utf8_step((const unsigned char *)input + start);
            previous_nonempty = false;
            continue;
        }
        faber_regex_builder_match(&output, input, last, start);
        faber_regex_builder_append(&output, replacement, strlen(replacement));
        last = end;
        previous_nonempty = end > start;
        for (size_t index = 0; index < group_count; ++index) {
            if (groups[index].rm_so >= 0) {
                groups[index].rm_so += (regoff_t)search;
                groups[index].rm_eo += (regoff_t)search;
            }
        }
        if (start == end) {
            if (end == length) break;
            search = end + faber_utf8_step((const unsigned char *)input + end);
        } else {
            search = end;
        }
    }
    faber_regex_builder_match(&output, input, last, length);
    {
        const char *bytes = output.bytes == NULL ? "" : output.bytes;
        faber_text result = faber_text_make(arena, bytes, output.length,
                                            faber_text_count_cps(bytes, output.length));
        free(output.bytes); free(groups); regfree(&compiled);
        return result;
    }
}

static inline faber_text faber_regex_replace_each(faber_arena *arena, const faber_regex *value,
                                                   faber_text input, faber_fn replacer) {
    typedef faber_text (*faber_replacer)(faber_arena *, void *, faber_match *);
    regex_t compiled = faber_regex_compile_posix(value);
    size_t group_count = value->translated[0] == '\0' ? 1 : compiled.re_nsub + 1;
    regmatch_t *groups = malloc(faber_collection_size_mul(group_count, sizeof *groups));
    size_t length = strlen(input), search = 0, last = 0;
    bool previous_nonempty = false;
    faber_regex_builder output = {0};
    if (groups == NULL) { regfree(&compiled); faber_trap("out of memory"); }
    for (;;) {
        int eflags = search > 0 ? REG_NOTBOL : 0;
        int result = regexec(&compiled, input + search, group_count, groups, eflags);
        size_t start, end;
        if (result == REG_NOMATCH) break;
        if (result != 0 || groups[0].rm_so < 0) {
            free(groups); free(output.bytes); regfree(&compiled);
            faber_trap("regex matcher failed");
        }
        start = search + (size_t)groups[0].rm_so;
        end = search + (size_t)groups[0].rm_eo;
        if (start == end && previous_nonempty) {
            if (start == length) break;
            search = start + faber_utf8_step((const unsigned char *)input + start);
            previous_nonempty = false;
            continue;
        }
        faber_regex_builder_match(&output, input, last, start);
        for (size_t index = 0; index < group_count; ++index) {
            if (groups[index].rm_so >= 0) {
                groups[index].rm_so += (regoff_t)search;
                groups[index].rm_eo += (regoff_t)search;
            }
        }
        {
            faber_match found = {input, value, groups, group_count};
            faber_text replacement = ((faber_replacer)replacer.code)(arena, replacer.env, &found);
            if (replacement == NULL) {
                free(groups); free(output.bytes); regfree(&compiled);
                faber_trap("regex replacement closure returned no text");
            }
            faber_regex_builder_append(&output, replacement, strlen(replacement));
        }
        last = end;
        previous_nonempty = end > start;
        if (start == end) {
            if (end == length) break;
            search = end + faber_utf8_step((const unsigned char *)input + end);
        } else {
            search = end;
        }
    }
    faber_regex_builder_match(&output, input, last, length);
    {
        const char *bytes = output.bytes == NULL ? "" : output.bytes;
        faber_text result = faber_text_make(arena, bytes, output.length,
                                            faber_text_count_cps(bytes, output.length));
        free(output.bytes); free(groups); regfree(&compiled);
        return result;
    }
}

#endif /* FABER_REGEX_H */
