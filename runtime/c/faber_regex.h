#ifndef FABER_REGEX_H
#define FABER_REGEX_H

#include <locale.h>
#include <regex.h>

/* Regex values retain the Faber pattern and flags, with the scanner lowering
   the portable dialect subset to POSIX extended regex syntax. Matching and
   global replacement are provided by the same POSIX regex implementation. */

typedef struct faber_vm_prog faber_vm_prog;

typedef struct faber_regex {
    const char *pattern;
    const char *flags;
    const char *translated;
    const char *error;
    unsigned options;
    const faber_vm_prog *vm;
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
        *error = "syntax: incomplete escape sequence";
        return false;
    }
    c = (unsigned char)pattern[i++];
    *index = i;
    switch (c) {
    case 'd':
        if (in_class) return faber_regex_append(out, capacity, used, "0-9", 3);
        return faber_regex_append(out, capacity, used, "[0-9]", 5);
    case 'D':
        if (in_class) { *error = "syntax: negative shorthand in character class"; return false; }
        return faber_regex_append(out, capacity, used, "[^0-9]", 6);
    case 'w':
        if (in_class) return faber_regex_append(out, capacity, used, "A-Za-z0-9_", 10);
        return faber_regex_append(out, capacity, used, "[A-Za-z0-9_]", 12);
    case 'W':
        if (in_class) { *error = "syntax: negative shorthand in character class"; return false; }
        return faber_regex_append(out, capacity, used, "[^A-Za-z0-9_]", 13);
    case 's':
        if (in_class) return faber_regex_append(out, capacity, used, "[:space:]", 9);
        return faber_regex_append(out, capacity, used, "[[:space:]]", 11);
    case 'S':
        if (in_class) { *error = "syntax: negative shorthand in character class"; return false; }
        return faber_regex_append(out, capacity, used, "[^[:space:]]", 12);
    case 'A':
        if (in_class) { *error = "syntax: assertion inside a character class"; return false; }
        return faber_regex_append_byte(out, capacity, used, '^');
    case 'z':
        if (in_class) { *error = "syntax: assertion inside a character class"; return false; }
        return faber_regex_append_byte(out, capacity, used, '$');
    case 'b':
        if (in_class) return faber_regex_append_byte(out, capacity, used, 8);
        return faber_regex_append(out, capacity, used, "\\b", 2);
    case 'B':
        if (in_class) { *error = "syntax: assertion inside a character class"; return false; }
        return faber_regex_append(out, capacity, used, "\\B", 2);
    case 'p': case 'P': case 'k': case 'u': case 'U':
        *error = (c == 'p' || c == 'P') ? "syntax: Unicode properties are not supported" :
                 (c == 'k' ? "backreference: backreferences are not supported" : "syntax: unsupported regex escape");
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
                *error = "syntax: invalid hexadecimal escape";
                return false;
            }
            cp = cp * 16u + digit;
            ++i;
            ++count;
        }
        if (count == 0 || (!braced && count != 2) || (braced && (i >= length || pattern[i] != '}'))) {
            *error = "syntax: invalid hexadecimal escape";
            return false;
        }
        if (braced) ++i;
        if (!faber_regex_append_codepoint(out, capacity, used, cp)) {
            *error = "syntax: invalid code point escape";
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
            *error = "syntax: unrecognized escape sequence";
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
                    *error = "syntax: unknown or unclosed POSIX class";
                    return NULL;
                }
                if (!faber_regex_append(out, capacity, &used, pattern + i, end + 2 - i)) goto too_long;
                i = end + 2;
                continue;
            }
            if (c == '[') { *error = "syntax: nested character classes are not supported"; return NULL; }
            if ((c == '&' || c == '-' || c == '~') && i + 1 < n && pattern[i + 1] == (char)c) {
                *error = "syntax: character class set operations are not supported";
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
                                    pattern[j] == '_' || (unsigned char)pattern[j] >= 0x80u)) {
                        *error = "syntax: invalid named group";
                        return NULL;
                    }
                    ++j;
                    while (j < n && ((pattern[j] >= 'A' && pattern[j] <= 'Z') ||
                                     (pattern[j] >= 'a' && pattern[j] <= 'z') ||
                                     (pattern[j] >= '0' && pattern[j] <= '9') ||
                                     pattern[j] == '_' || (unsigned char)pattern[j] >= 0x80u)) {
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
                                        pattern[j] == '_' || (unsigned char)pattern[j] >= 0x80u)) {
                            *error = "syntax: invalid named group";
                            return NULL;
                        }
                        ++j;
                        while (j < n && ((pattern[j] >= 'A' && pattern[j] <= 'Z') ||
                                         (pattern[j] >= 'a' && pattern[j] <= 'z') ||
                                         (pattern[j] >= '0' && pattern[j] <= '9') ||
                                         pattern[j] == '_' || (unsigned char)pattern[j] >= 0x80u)) {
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
                            if (negated) { *error = "syntax: repeated flag negation"; return NULL; }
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
                        if ((seen & flag) != 0) { *error = "syntax: duplicate inline regex flag"; return NULL; }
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
                        *error = "syntax: empty or unclosed inline flags";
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
            if (depth == 0) { *error = "syntax: unopened group"; return NULL; }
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
    if (in_class) { *error = "syntax: unclosed character class"; return NULL; }
    if (depth != 0) { *error = "syntax: unclosed group"; return NULL; }
    *options = bits;
    return out;
too_long:
    *error = "regex translation buffer overflow";
    return NULL;
}

/* -------------------------------------------------------------------------
   PikeVM bytecode compiler and executor (RE2 leftmost-first semantics)
   ------------------------------------------------------------------------- */

typedef enum faber_vm_op {
    FABER_VM_MATCH = 0,
    FABER_VM_CHAR,
    FABER_VM_ANY,
    FABER_VM_CLASS,
    FABER_VM_BOL,
    FABER_VM_EOL,
    FABER_VM_TEXT_START,
    FABER_VM_TEXT_END,
    FABER_VM_WORD_BOUND,
    FABER_VM_NONWORD_BOUND,
    FABER_VM_SAVE,
    FABER_VM_JUMP,
    FABER_VM_SPLIT
} faber_vm_op;

typedef struct faber_vm_insn {
    unsigned char op;
    unsigned char flags;
    uint32_t target1;
    uint32_t target2;
} faber_vm_insn;

typedef struct faber_vm_range {
    uint32_t lo;
    uint32_t hi;
} faber_vm_range;

typedef struct faber_vm_class {
    bool negated;
    bool case_insensitive;
    uint32_t range_start;
    uint32_t range_count;
} faber_vm_class;

typedef struct faber_vm_name {
    const char *name;
    size_t group;
} faber_vm_name;

struct faber_vm_prog {
    faber_vm_insn *insns;
    size_t insn_count;
    faber_vm_class *classes;
    size_t class_count;
    faber_vm_range *ranges;
    size_t range_count;
    faber_vm_name *names;
    size_t name_count;
    size_t group_count; /* 1 + capture groups */
};

typedef struct faber_vm_builder {
    const char *pattern;
    size_t length;
    size_t pos;
    unsigned bits;
    size_t next_group;
    size_t max_group;
    size_t recorded_groups;

    faber_vm_insn *insns;
    size_t insn_count;
    size_t insn_cap;

    faber_vm_class *classes;
    size_t class_count;
    size_t class_cap;

    faber_vm_range *ranges;
    size_t range_count;
    size_t range_cap;

    faber_vm_name *names;
    size_t name_count;
    size_t name_cap;

    faber_arena *arena;
    const char *error;
} faber_vm_builder;

static inline uint32_t faber_vm_decode_utf8(const char *text, size_t at, size_t length,
                                            size_t *next_at) {
    unsigned char b0 = (unsigned char)text[at];
    if (b0 < 0x80u) {
        *next_at = at + 1;
        return b0;
    }
    if ((b0 & 0xe0u) == 0xc0u && at + 1 < length) {
        *next_at = at + 2;
        return ((uint32_t)(b0 & 0x1fu) << 6) | ((uint32_t)text[at + 1] & 0x3fu);
    }
    if ((b0 & 0xf0u) == 0xe0u && at + 2 < length) {
        *next_at = at + 3;
        return ((uint32_t)(b0 & 0x0fu) << 12) |
               (((uint32_t)text[at + 1] & 0x3fu) << 6) |
               ((uint32_t)text[at + 2] & 0x3fu);
    }
    if ((b0 & 0xf8u) == 0xf0u && at + 3 < length) {
        *next_at = at + 4;
        return ((uint32_t)(b0 & 0x07u) << 18) |
               (((uint32_t)text[at + 1] & 0x3fu) << 12) |
               (((uint32_t)text[at + 2] & 0x3fu) << 6) |
               ((uint32_t)text[at + 3] & 0x3fu);
    }
    *next_at = at + 1;
    return b0;
}

typedef struct faber_vm_fold_run {
    uint32_t lo;
    uint32_t hi;
    int32_t delta;
    unsigned char is_alt;
} faber_vm_fold_run;

typedef struct faber_vm_fold_pair {
    uint32_t cp;
    uint32_t next;
} faber_vm_fold_pair;

static inline uint32_t faber_vm_fold_next(uint32_t cp) {
    static const faber_vm_fold_run runs[] = {
        {0x0041u, 0x005au, 32, 0u}, {0x0061u, 0x006au, -32, 0u}, {0x006cu, 0x0072u, -32, 0u},
        {0x0074u, 0x007au, -32, 0u}, {0x00c0u, 0x00d6u, 32, 0u}, {0x00d8u, 0x00deu, 32, 0u},
        {0x00e0u, 0x00e4u, -32, 0u}, {0x00e6u, 0x00f6u, -32, 0u}, {0x00f8u, 0x00feu, -32, 0u},
        {0x0100u, 0x012fu, 0, 1u}, {0x0132u, 0x0137u, 0, 1u}, {0x0139u, 0x0148u, 0, 1u},
        {0x014au, 0x0177u, 0, 1u}, {0x0179u, 0x017eu, 0, 1u}, {0x0182u, 0x0185u, 0, 1u},
        {0x01a0u, 0x01a5u, 0, 1u}, {0x01b3u, 0x01b6u, 0, 1u}, {0x01cdu, 0x01dcu, 0, 1u},
        {0x01deu, 0x01efu, 0, 1u}, {0x01f8u, 0x021fu, 0, 1u}, {0x0222u, 0x0233u, 0, 1u},
        {0x0246u, 0x024fu, 0, 1u}, {0x0370u, 0x0373u, 0, 1u}, {0x037bu, 0x037du, 130, 0u},
        {0x0388u, 0x038au, 37, 0u}, {0x0391u, 0x03a1u, 32, 0u}, {0x03a4u, 0x03abu, 32, 0u},
        {0x03adu, 0x03afu, -37, 0u}, {0x03bdu, 0x03bfu, -32, 0u}, {0x03c3u, 0x03c5u, -32, 0u},
        {0x03d8u, 0x03efu, 0, 1u}, {0x03fdu, 0x03ffu, -130, 0u}, {0x0400u, 0x040fu, 80, 0u},
        {0x0410u, 0x042fu, 32, 0u}, {0x0435u, 0x043du, -32, 0u}, {0x0443u, 0x0449u, -32, 0u},
        {0x044bu, 0x044fu, -32, 0u}, {0x0450u, 0x045fu, -80, 0u}, {0x0464u, 0x0481u, 0, 1u},
        {0x048au, 0x04bfu, 0, 1u}, {0x04c1u, 0x04ceu, 0, 1u}, {0x04d0u, 0x052fu, 0, 1u},
        {0x0531u, 0x0556u, 48, 0u}, {0x0561u, 0x0586u, -48, 0u}, {0x10a0u, 0x10c5u, 7264, 0u},
        {0x10d0u, 0x10fau, 3008, 0u}, {0x10fdu, 0x10ffu, 3008, 0u}, {0x13a0u, 0x13efu, 38864, 0u},
        {0x13f0u, 0x13f5u, 8, 0u}, {0x13f8u, 0x13fdu, -8, 0u}, {0x1c90u, 0x1cbau, -3008, 0u},
        {0x1cbdu, 0x1cbfu, -3008, 0u}, {0x1e00u, 0x1e5fu, 0, 1u}, {0x1e62u, 0x1e95u, 0, 1u},
        {0x1ea0u, 0x1effu, 0, 1u}, {0x1f00u, 0x1f07u, 8, 0u}, {0x1f08u, 0x1f0fu, -8, 0u},
        {0x1f10u, 0x1f15u, 8, 0u}, {0x1f18u, 0x1f1du, -8, 0u}, {0x1f20u, 0x1f27u, 8, 0u},
        {0x1f28u, 0x1f2fu, -8, 0u}, {0x1f30u, 0x1f37u, 8, 0u}, {0x1f38u, 0x1f3fu, -8, 0u},
        {0x1f40u, 0x1f45u, 8, 0u}, {0x1f48u, 0x1f4du, -8, 0u}, {0x1f60u, 0x1f67u, 8, 0u},
        {0x1f68u, 0x1f6fu, -8, 0u}, {0x1f72u, 0x1f75u, 86, 0u}, {0x1f80u, 0x1f87u, 8, 0u},
        {0x1f88u, 0x1f8fu, -8, 0u}, {0x1f90u, 0x1f97u, 8, 0u}, {0x1f98u, 0x1f9fu, -8, 0u},
        {0x1fa0u, 0x1fa7u, 8, 0u}, {0x1fa8u, 0x1fafu, -8, 0u}, {0x1fc8u, 0x1fcbu, -86, 0u},
        {0x2160u, 0x216fu, 16, 0u}, {0x2170u, 0x217fu, -16, 0u}, {0x24b6u, 0x24cfu, 26, 0u},
        {0x24d0u, 0x24e9u, -26, 0u}, {0x2c00u, 0x2c2fu, 48, 0u}, {0x2c30u, 0x2c5fu, -48, 0u},
        {0x2c67u, 0x2c6cu, 0, 1u}, {0x2c80u, 0x2ce3u, 0, 1u}, {0x2cebu, 0x2ceeu, 0, 1u},
        {0x2d00u, 0x2d25u, -7264, 0u}, {0xa640u, 0xa649u, 0, 1u}, {0xa64cu, 0xa66du, 0, 1u},
        {0xa680u, 0xa69bu, 0, 1u}, {0xa722u, 0xa72fu, 0, 1u}, {0xa732u, 0xa76fu, 0, 1u},
        {0xa779u, 0xa77cu, 0, 1u}, {0xa77eu, 0xa787u, 0, 1u}, {0xa790u, 0xa793u, 0, 1u},
        {0xa796u, 0xa7a9u, 0, 1u}, {0xa7b4u, 0xa7c3u, 0, 1u}, {0xa7c7u, 0xa7cau, 0, 1u},
        {0xa7d6u, 0xa7dbu, 0, 1u}, {0xab70u, 0xabbfu, -38864, 0u}, {0xff21u, 0xff3au, 32, 0u},
        {0xff41u, 0xff5au, -32, 0u}, {0x10400u, 0x10427u, 40, 0u}, {0x10428u, 0x1044fu, -40, 0u},
        {0x104b0u, 0x104d3u, 40, 0u}, {0x104d8u, 0x104fbu, -40, 0u}, {0x10570u, 0x1057au, 39, 0u},
        {0x1057cu, 0x1058au, 39, 0u}, {0x1058cu, 0x10592u, 39, 0u}, {0x10597u, 0x105a1u, -39, 0u},
        {0x105a3u, 0x105b1u, -39, 0u}, {0x105b3u, 0x105b9u, -39, 0u}, {0x10c80u, 0x10cb2u, 64, 0u},
        {0x10cc0u, 0x10cf2u, -64, 0u}, {0x10d50u, 0x10d65u, 32, 0u}, {0x10d70u, 0x10d85u, -32, 0u},
        {0x118a0u, 0x118bfu, 32, 0u}, {0x118c0u, 0x118dfu, -32, 0u}, {0x16e40u, 0x16e5fu, 32, 0u},
        {0x16e60u, 0x16e7fu, -32, 0u}, {0x1e900u, 0x1e921u, 34, 0u}, {0x1e922u, 0x1e943u, -34, 0u}
    };
    static const faber_vm_fold_pair singles[] = {
        {0x006bu, 0x212au}, {0x0073u, 0x017fu}, {0x00b5u, 0x039cu}, {0x00dfu, 0x1e9eu},
        {0x00e5u, 0x212bu}, {0x00ffu, 0x0178u}, {0x0178u, 0x00ffu}, {0x017fu, 0x0053u},
        {0x0180u, 0x0243u}, {0x0181u, 0x0253u}, {0x0186u, 0x0254u}, {0x0187u, 0x0188u},
        {0x0188u, 0x0187u}, {0x0189u, 0x0256u}, {0x018au, 0x0257u}, {0x018bu, 0x018cu},
        {0x018cu, 0x018bu}, {0x018eu, 0x01ddu}, {0x018fu, 0x0259u}, {0x0190u, 0x025bu},
        {0x0191u, 0x0192u}, {0x0192u, 0x0191u}, {0x0193u, 0x0260u}, {0x0194u, 0x0263u},
        {0x0195u, 0x01f6u}, {0x0196u, 0x0269u}, {0x0197u, 0x0268u}, {0x0198u, 0x0199u},
        {0x0199u, 0x0198u}, {0x019au, 0x023du}, {0x019bu, 0xa7dcu}, {0x019cu, 0x026fu},
        {0x019du, 0x0272u}, {0x019eu, 0x0220u}, {0x019fu, 0x0275u}, {0x01a6u, 0x0280u},
        {0x01a7u, 0x01a8u}, {0x01a8u, 0x01a7u}, {0x01a9u, 0x0283u}, {0x01acu, 0x01adu},
        {0x01adu, 0x01acu}, {0x01aeu, 0x0288u}, {0x01afu, 0x01b0u}, {0x01b0u, 0x01afu},
        {0x01b1u, 0x028au}, {0x01b2u, 0x028bu}, {0x01b7u, 0x0292u}, {0x01b8u, 0x01b9u},
        {0x01b9u, 0x01b8u}, {0x01bcu, 0x01bdu}, {0x01bdu, 0x01bcu}, {0x01bfu, 0x01f7u},
        {0x01c4u, 0x01c5u}, {0x01c5u, 0x01c6u}, {0x01c6u, 0x01c4u}, {0x01c7u, 0x01c8u},
        {0x01c8u, 0x01c9u}, {0x01c9u, 0x01c7u}, {0x01cau, 0x01cbu}, {0x01cbu, 0x01ccu},
        {0x01ccu, 0x01cau}, {0x01ddu, 0x018eu}, {0x01f1u, 0x01f2u}, {0x01f2u, 0x01f3u},
        {0x01f3u, 0x01f1u}, {0x01f4u, 0x01f5u}, {0x01f5u, 0x01f4u}, {0x01f6u, 0x0195u},
        {0x01f7u, 0x01bfu}, {0x0220u, 0x019eu}, {0x023au, 0x2c65u}, {0x023bu, 0x023cu},
        {0x023cu, 0x023bu}, {0x023du, 0x019au}, {0x023eu, 0x2c66u}, {0x023fu, 0x2c7eu},
        {0x0240u, 0x2c7fu}, {0x0241u, 0x0242u}, {0x0242u, 0x0241u}, {0x0243u, 0x0180u},
        {0x0244u, 0x0289u}, {0x0245u, 0x028cu}, {0x0250u, 0x2c6fu}, {0x0251u, 0x2c6du},
        {0x0252u, 0x2c70u}, {0x0253u, 0x0181u}, {0x0254u, 0x0186u}, {0x0256u, 0x0189u},
        {0x0257u, 0x018au}, {0x0259u, 0x018fu}, {0x025bu, 0x0190u}, {0x025cu, 0xa7abu},
        {0x0260u, 0x0193u}, {0x0261u, 0xa7acu}, {0x0263u, 0x0194u}, {0x0264u, 0xa7cbu},
        {0x0265u, 0xa78du}, {0x0266u, 0xa7aau}, {0x0268u, 0x0197u}, {0x0269u, 0x0196u},
        {0x026au, 0xa7aeu}, {0x026bu, 0x2c62u}, {0x026cu, 0xa7adu}, {0x026fu, 0x019cu},
        {0x0271u, 0x2c6eu}, {0x0272u, 0x019du}, {0x0275u, 0x019fu}, {0x027du, 0x2c64u},
        {0x0280u, 0x01a6u}, {0x0282u, 0xa7c5u}, {0x0283u, 0x01a9u}, {0x0287u, 0xa7b1u},
        {0x0288u, 0x01aeu}, {0x0289u, 0x0244u}, {0x028au, 0x01b1u}, {0x028bu, 0x01b2u},
        {0x028cu, 0x0245u}, {0x0292u, 0x01b7u}, {0x029du, 0xa7b2u}, {0x029eu, 0xa7b0u},
        {0x0345u, 0x0399u}, {0x0376u, 0x0377u}, {0x0377u, 0x0376u}, {0x037fu, 0x03f3u},
        {0x0386u, 0x03acu}, {0x038cu, 0x03ccu}, {0x038eu, 0x03cdu}, {0x038fu, 0x03ceu},
        {0x0390u, 0x1fd3u}, {0x03a3u, 0x03c2u}, {0x03acu, 0x0386u}, {0x03b0u, 0x1fe3u},
        {0x03b1u, 0x0391u}, {0x03b2u, 0x03d0u}, {0x03b3u, 0x0393u}, {0x03b4u, 0x0394u},
        {0x03b5u, 0x03f5u}, {0x03b6u, 0x0396u}, {0x03b7u, 0x0397u}, {0x03b8u, 0x03d1u},
        {0x03b9u, 0x1fbeu}, {0x03bau, 0x03f0u}, {0x03bbu, 0x039bu}, {0x03bcu, 0x00b5u},
        {0x03c0u, 0x03d6u}, {0x03c1u, 0x03f1u}, {0x03c2u, 0x03c3u}, {0x03c6u, 0x03d5u},
        {0x03c7u, 0x03a7u}, {0x03c8u, 0x03a8u}, {0x03c9u, 0x2126u}, {0x03cau, 0x03aau},
        {0x03cbu, 0x03abu}, {0x03ccu, 0x038cu}, {0x03cdu, 0x038eu}, {0x03ceu, 0x038fu},
        {0x03cfu, 0x03d7u}, {0x03d0u, 0x0392u}, {0x03d1u, 0x03f4u}, {0x03d5u, 0x03a6u},
        {0x03d6u, 0x03a0u}, {0x03d7u, 0x03cfu}, {0x03f0u, 0x039au}, {0x03f1u, 0x03a1u},
        {0x03f2u, 0x03f9u}, {0x03f3u, 0x037fu}, {0x03f4u, 0x0398u}, {0x03f5u, 0x0395u},
        {0x03f7u, 0x03f8u}, {0x03f8u, 0x03f7u}, {0x03f9u, 0x03f2u}, {0x03fau, 0x03fbu},
        {0x03fbu, 0x03fau}, {0x0430u, 0x0410u}, {0x0431u, 0x0411u}, {0x0432u, 0x1c80u},
        {0x0433u, 0x0413u}, {0x0434u, 0x1c81u}, {0x043eu, 0x1c82u}, {0x043fu, 0x041fu},
        {0x0440u, 0x0420u}, {0x0441u, 0x1c83u}, {0x0442u, 0x1c84u}, {0x044au, 0x1c86u},
        {0x0460u, 0x0461u}, {0x0461u, 0x0460u}, {0x0462u, 0x0463u}, {0x0463u, 0x1c87u},
        {0x04c0u, 0x04cfu}, {0x04cfu, 0x04c0u}, {0x10c7u, 0x2d27u}, {0x10cdu, 0x2d2du},
        {0x1c80u, 0x0412u}, {0x1c81u, 0x0414u}, {0x1c82u, 0x041eu}, {0x1c83u, 0x0421u},
        {0x1c84u, 0x1c85u}, {0x1c85u, 0x0422u}, {0x1c86u, 0x042au}, {0x1c87u, 0x0462u},
        {0x1c88u, 0xa64au}, {0x1c89u, 0x1c8au}, {0x1c8au, 0x1c89u}, {0x1d79u, 0xa77du},
        {0x1d7du, 0x2c63u}, {0x1d8eu, 0xa7c6u}, {0x1e60u, 0x1e61u}, {0x1e61u, 0x1e9bu},
        {0x1e9bu, 0x1e60u}, {0x1e9eu, 0x00dfu}, {0x1f51u, 0x1f59u}, {0x1f53u, 0x1f5bu},
        {0x1f55u, 0x1f5du}, {0x1f57u, 0x1f5fu}, {0x1f59u, 0x1f51u}, {0x1f5bu, 0x1f53u},
        {0x1f5du, 0x1f55u}, {0x1f5fu, 0x1f57u}, {0x1f70u, 0x1fbau}, {0x1f71u, 0x1fbbu},
        {0x1f76u, 0x1fdau}, {0x1f77u, 0x1fdbu}, {0x1f78u, 0x1ff8u}, {0x1f79u, 0x1ff9u},
        {0x1f7au, 0x1feau}, {0x1f7bu, 0x1febu}, {0x1f7cu, 0x1ffau}, {0x1f7du, 0x1ffbu},
        {0x1fb0u, 0x1fb8u}, {0x1fb1u, 0x1fb9u}, {0x1fb3u, 0x1fbcu}, {0x1fb8u, 0x1fb0u},
        {0x1fb9u, 0x1fb1u}, {0x1fbau, 0x1f70u}, {0x1fbbu, 0x1f71u}, {0x1fbcu, 0x1fb3u},
        {0x1fbeu, 0x0345u}, {0x1fc3u, 0x1fccu}, {0x1fccu, 0x1fc3u}, {0x1fd0u, 0x1fd8u},
        {0x1fd1u, 0x1fd9u}, {0x1fd3u, 0x0390u}, {0x1fd8u, 0x1fd0u}, {0x1fd9u, 0x1fd1u},
        {0x1fdau, 0x1f76u}, {0x1fdbu, 0x1f77u}, {0x1fe0u, 0x1fe8u}, {0x1fe1u, 0x1fe9u},
        {0x1fe3u, 0x03b0u}, {0x1fe5u, 0x1fecu}, {0x1fe8u, 0x1fe0u}, {0x1fe9u, 0x1fe1u},
        {0x1feau, 0x1f7au}, {0x1febu, 0x1f7bu}, {0x1fecu, 0x1fe5u}, {0x1ff3u, 0x1ffcu},
        {0x1ff8u, 0x1f78u}, {0x1ff9u, 0x1f79u}, {0x1ffau, 0x1f7cu}, {0x1ffbu, 0x1f7du},
        {0x1ffcu, 0x1ff3u}, {0x2126u, 0x03a9u}, {0x212au, 0x004bu}, {0x212bu, 0x00c5u},
        {0x2132u, 0x214eu}, {0x214eu, 0x2132u}, {0x2183u, 0x2184u}, {0x2184u, 0x2183u},
        {0x2c60u, 0x2c61u}, {0x2c61u, 0x2c60u}, {0x2c62u, 0x026bu}, {0x2c63u, 0x1d7du},
        {0x2c64u, 0x027du}, {0x2c65u, 0x023au}, {0x2c66u, 0x023eu}, {0x2c6du, 0x0251u},
        {0x2c6eu, 0x0271u}, {0x2c6fu, 0x0250u}, {0x2c70u, 0x0252u}, {0x2c72u, 0x2c73u},
        {0x2c73u, 0x2c72u}, {0x2c75u, 0x2c76u}, {0x2c76u, 0x2c75u}, {0x2c7eu, 0x023fu},
        {0x2c7fu, 0x0240u}, {0x2cf2u, 0x2cf3u}, {0x2cf3u, 0x2cf2u}, {0x2d27u, 0x10c7u},
        {0x2d2du, 0x10cdu}, {0xa64au, 0xa64bu}, {0xa64bu, 0x1c88u}, {0xa77du, 0x1d79u},
        {0xa78bu, 0xa78cu}, {0xa78cu, 0xa78bu}, {0xa78du, 0x0265u}, {0xa794u, 0xa7c4u},
        {0xa7aau, 0x0266u}, {0xa7abu, 0x025cu}, {0xa7acu, 0x0261u}, {0xa7adu, 0x026cu},
        {0xa7aeu, 0x026au}, {0xa7b0u, 0x029eu}, {0xa7b1u, 0x0287u}, {0xa7b2u, 0x029du},
        {0xa7b3u, 0xab53u}, {0xa7c4u, 0xa794u}, {0xa7c5u, 0x0282u}, {0xa7c6u, 0x1d8eu},
        {0xa7cbu, 0x0264u}, {0xa7ccu, 0xa7cdu}, {0xa7cdu, 0xa7ccu}, {0xa7d0u, 0xa7d1u},
        {0xa7d1u, 0xa7d0u}, {0xa7dcu, 0x019bu}, {0xa7f5u, 0xa7f6u}, {0xa7f6u, 0xa7f5u},
        {0xab53u, 0xa7b3u}, {0xfb05u, 0xfb06u}, {0xfb06u, 0xfb05u}, {0x10594u, 0x105bbu},
        {0x10595u, 0x105bcu}, {0x105bbu, 0x10594u}, {0x105bcu, 0x10595u}
    };
    size_t lo = 0, hi = sizeof runs / sizeof runs[0];
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        if (cp < runs[mid].lo) hi = mid;
        else if (cp > runs[mid].hi) lo = mid + 1u;
        else if (runs[mid].is_alt) return ((cp - runs[mid].lo) & 1u) == 0u ? cp + 1u : cp - 1u;
        else return (uint32_t)((int64_t)cp + (int64_t)runs[mid].delta);
    }
    lo = 0;
    hi = sizeof singles / sizeof singles[0];
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        if (cp < singles[mid].cp) hi = mid;
        else if (cp > singles[mid].cp) lo = mid + 1u;
        else return singles[mid].next;
    }
    return cp;
}

static inline uint32_t faber_vm_emit(faber_vm_builder *b, unsigned char op, unsigned char flags,
                                     uint32_t t1, uint32_t t2) {
    if (b->insn_count == b->insn_cap) {
        size_t cap = b->insn_cap == 0 ? 32 : b->insn_cap * 2;
        faber_vm_insn *grown = realloc(b->insns, faber_collection_size_mul(cap, sizeof *grown));
        if (grown == NULL) faber_trap("out of memory");
        b->insns = grown;
        b->insn_cap = cap;
    }
    b->insns[b->insn_count] = (faber_vm_insn){op, flags, t1, t2};
    return (uint32_t)(b->insn_count++);
}

static inline void faber_vm_insert(faber_vm_builder *b, size_t at, faber_vm_insn insn) {
    (void)faber_vm_emit(b, 0, 0, 0, 0);
    if (b->insn_count - 1 > at) {
        memmove(b->insns + at + 1, b->insns + at,
                (b->insn_count - 1 - at) * sizeof *b->insns);
    }
    b->insns[at] = insn;
    /* Adjust internal JUMP/SPLIT targets that point at or after `at`. */
    for (size_t k = at + 1; k < b->insn_count; ++k) {
        if (b->insns[k].op == FABER_VM_JUMP || b->insns[k].op == FABER_VM_SPLIT) {
            if (b->insns[k].target1 >= at) b->insns[k].target1 += 1;
            if (b->insns[k].op == FABER_VM_SPLIT && b->insns[k].target2 >= at) {
                b->insns[k].target2 += 1;
            }
        }
    }
}

static inline void faber_vm_add_range(faber_vm_builder *b, uint32_t lo, uint32_t hi) {
    if (b->range_count == b->range_cap) {
        size_t cap = b->range_cap == 0 ? 16 : b->range_cap * 2;
        faber_vm_range *grown = realloc(b->ranges, faber_collection_size_mul(cap, sizeof *grown));
        if (grown == NULL) faber_trap("out of memory");
        b->ranges = grown;
        b->range_cap = cap;
    }
    b->ranges[b->range_count++] = (faber_vm_range){lo, hi};
}

static inline uint32_t faber_vm_finish_class(faber_vm_builder *b, bool negated,
                                             bool case_insensitive, size_t range_start) {
    if (b->class_count == b->class_cap) {
        size_t cap = b->class_cap == 0 ? 8 : b->class_cap * 2;
        faber_vm_class *grown = realloc(b->classes, faber_collection_size_mul(cap, sizeof *grown));
        if (grown == NULL) faber_trap("out of memory");
        b->classes = grown;
        b->class_cap = cap;
    }
    b->classes[b->class_count] = (faber_vm_class){
        negated, case_insensitive, (uint32_t)range_start, (uint32_t)(b->range_count - range_start)
    };
    return (uint32_t)(b->class_count++);
}

static inline void faber_vm_add_posix_ranges(faber_vm_builder *b, const char *name, size_t len) {
    bool neg = false;
    if (len > 0 && name[0] == '^') {
        neg = true;
        ++name;
        --len;
    }
    if (!neg) {
        if (len == 5 && memcmp(name, "digit", 5) == 0) {
            faber_vm_add_range(b, '0', '9');
        } else if (len == 5 && memcmp(name, "lower", 5) == 0) {
            faber_vm_add_range(b, 'a', 'z');
        } else if (len == 5 && memcmp(name, "upper", 5) == 0) {
            faber_vm_add_range(b, 'A', 'Z');
        } else if (len == 5 && memcmp(name, "alpha", 5) == 0) {
            faber_vm_add_range(b, 'A', 'Z');
            faber_vm_add_range(b, 'a', 'z');
        } else if (len == 5 && memcmp(name, "alnum", 5) == 0) {
            faber_vm_add_range(b, '0', '9');
            faber_vm_add_range(b, 'A', 'Z');
            faber_vm_add_range(b, 'a', 'z');
        } else if (len == 4 && memcmp(name, "word", 4) == 0) {
            faber_vm_add_range(b, '0', '9');
            faber_vm_add_range(b, 'A', 'Z');
            faber_vm_add_range(b, '_', '_');
            faber_vm_add_range(b, 'a', 'z');
        } else if (len == 5 && memcmp(name, "ascii", 5) == 0) {
            faber_vm_add_range(b, 0, 0x7fu);
        } else if (len == 5 && memcmp(name, "blank", 5) == 0) {
            faber_vm_add_range(b, '\t', '\t');
            faber_vm_add_range(b, ' ', ' ');
        } else if (len == 5 && memcmp(name, "cntrl", 5) == 0) {
            faber_vm_add_range(b, 0, 0x1fu);
            faber_vm_add_range(b, 0x7fu, 0x7fu);
        } else if (len == 5 && memcmp(name, "space", 5) == 0) {
            faber_vm_add_range(b, '\t', '\r');
            faber_vm_add_range(b, ' ', ' ');
        } else if (len == 6 && memcmp(name, "xdigit", 6) == 0) {
            faber_vm_add_range(b, '0', '9');
            faber_vm_add_range(b, 'A', 'F');
            faber_vm_add_range(b, 'a', 'f');
        } else if (len == 5 && memcmp(name, "graph", 5) == 0) {
            faber_vm_add_range(b, 0x21u, 0x7eu);
        } else if (len == 5 && memcmp(name, "print", 5) == 0) {
            faber_vm_add_range(b, 0x20u, 0x7eu);
        } else if (len == 5 && memcmp(name, "punct", 5) == 0) {
            faber_vm_add_range(b, 0x21u, 0x2fu);
            faber_vm_add_range(b, 0x3au, 0x40u);
            faber_vm_add_range(b, 0x5bu, 0x60u);
            faber_vm_add_range(b, 0x7bu, 0x7eu);
        }
        return;
    }
    /* Negated POSIX class [:^name:]: compute complement over 0..0x10FFFF. */
    {
        size_t pos_start = b->range_count;
        uint32_t cursor = 0;
        faber_vm_add_posix_ranges(b, name, len);
        size_t pos_end = b->range_count;
        /* Sort small ASCII range list (max 4 ranges) */
        for (size_t a = pos_start; a < pos_end; ++a) {
            for (size_t c = a + 1; c < pos_end; ++c) {
                if (b->ranges[c].lo < b->ranges[a].lo) {
                    faber_vm_range tmp = b->ranges[a];
                    b->ranges[a] = b->ranges[c];
                    b->ranges[c] = tmp;
                }
            }
        }
        faber_vm_range tmp[8];
        size_t count = pos_end - pos_start;
        if (count > 8) count = 8;
        memcpy(tmp, b->ranges + pos_start, count * sizeof *tmp);
        b->range_count = pos_start;
        for (size_t k = 0; k < count; ++k) {
            if (cursor < tmp[k].lo) faber_vm_add_range(b, cursor, tmp[k].lo - 1u);
            if (tmp[k].hi + 1u > cursor) cursor = tmp[k].hi + 1u;
        }
        if (cursor <= 0x10ffffu) faber_vm_add_range(b, cursor, 0x10ffffu);
    }
}

static inline void faber_vm_skip_verbose(faber_vm_builder *b) {
    if ((b->bits & FABER_REGEX_VERBOSE) == 0) return;
    while (b->pos < b->length) {
        unsigned char c = (unsigned char)b->pattern[b->pos];
        if (faber_regex_space(c)) {
            ++b->pos;
        } else if (c == '#') {
            while (b->pos < b->length && b->pattern[b->pos] != '\n') ++b->pos;
        } else {
            break;
        }
    }
}

static inline uint32_t faber_vm_parse_escape_cp(faber_vm_builder *b) {
    unsigned char c = (unsigned char)b->pattern[b->pos++];
    switch (c) {
    case 'n': return '\n';
    case 'r': return '\r';
    case 't': return '\t';
    case 'f': return '\f';
    case 'v': return '\v';
    case 'a': return '\a';
    case 'b': return 8u;
    case 'x': {
        unsigned cp = 0, digit;
        bool braced = b->pos < b->length && b->pattern[b->pos] == '{';
        if (braced) ++b->pos;
        while (b->pos < b->length && (braced ? b->pattern[b->pos] != '}' : true)) {
            if (!faber_regex_hex((unsigned char)b->pattern[b->pos], &digit)) break;
            cp = cp * 16u + digit;
            ++b->pos;
            if (!braced && b->pos >= 2 &&
                faber_regex_hex((unsigned char)b->pattern[b->pos - 2], &digit)) {
                /* 2 hex digits consumed */
                if (b->pos >= 2 && b->pattern[b->pos - 2] != 'x') break;
            }
        }
        if (braced && b->pos < b->length && b->pattern[b->pos] == '}') ++b->pos;
        return cp;
    }
    default: return c;
    }
}

static inline uint32_t faber_vm_parse_hex_escape(faber_vm_builder *b) {
    unsigned cp = 0, digit;
    size_t count = 0;
    bool braced = b->pos < b->length && b->pattern[b->pos] == '{';
    if (braced) ++b->pos;
    while (b->pos < b->length && (braced ? b->pattern[b->pos] != '}' : count < 2)) {
        if (!faber_regex_hex((unsigned char)b->pattern[b->pos], &digit)) break;
        cp = cp * 16u + digit;
        ++b->pos;
        ++count;
    }
    if (braced && b->pos < b->length && b->pattern[b->pos] == '}') ++b->pos;
    return cp;
}

static inline bool faber_vm_parse_alt(faber_vm_builder *b);

static inline bool faber_vm_parse_class(faber_vm_builder *b) {
    bool negated = false, first = true;
    size_t range_start = b->range_count;
    ++b->pos; /* skip '[' */
    if (b->pos < b->length && b->pattern[b->pos] == '^') {
        negated = true;
        ++b->pos;
    }
    while (b->pos < b->length) {
        unsigned char c;
        uint32_t cp;
        bool is_single = false;
        faber_vm_skip_verbose(b);
        if (b->pos >= b->length) break;
        c = (unsigned char)b->pattern[b->pos];
        if (c == ']' && !first) {
            ++b->pos;
            break;
        }
        first = false;
        if (c == '[' && b->pos + 1 < b->length && b->pattern[b->pos + 1] == ':') {
            size_t end = b->pos + 2;
            while (end + 1 < b->length &&
                   !(b->pattern[end] == ':' && b->pattern[end + 1] == ']')) {
                ++end;
            }
            faber_vm_add_posix_ranges(b, b->pattern + b->pos + 2, end - (b->pos + 2));
            b->pos = end + 2;
            continue;
        }
        if (c == '\\') {
            ++b->pos;
            unsigned char esc = (unsigned char)b->pattern[b->pos++];
            if (esc == 'd') {
                faber_vm_add_range(b, '0', '9');
            } else if (esc == 'w') {
                faber_vm_add_range(b, '0', '9');
                faber_vm_add_range(b, 'A', 'Z');
                faber_vm_add_range(b, '_', '_');
                faber_vm_add_range(b, 'a', 'z');
            } else if (esc == 's') {
                faber_vm_add_range(b, '\t', '\n');
                faber_vm_add_range(b, '\f', '\r');
                faber_vm_add_range(b, ' ', ' ');
            } else if (esc == 'x') {
                cp = faber_vm_parse_hex_escape(b);
                is_single = true;
            } else {
                switch (esc) {
                case 'n': cp = '\n'; break;
                case 'r': cp = '\r'; break;
                case 't': cp = '\t'; break;
                case 'f': cp = '\f'; break;
                case 'v': cp = '\v'; break;
                case 'a': cp = '\a'; break;
                case 'b': cp = 8u; break;
                default: cp = esc; break;
                }
                is_single = true;
            }
        } else {
            size_t next_pos = b->pos;
            cp = faber_vm_decode_utf8(b->pattern, b->pos, b->length, &next_pos);
            b->pos = next_pos;
            is_single = true;
        }
        if (is_single) {
            bool added_range = false;
            faber_vm_skip_verbose(b);
            if (b->pos < b->length && b->pattern[b->pos] == '-') {
                size_t dash_pos = b->pos;
                ++b->pos; /* skip '-' */
                faber_vm_skip_verbose(b);
                if (b->pos < b->length && b->pattern[b->pos] != ']') {
                    uint32_t hi;
                    if (b->pattern[b->pos] == '\\') {
                        ++b->pos;
                        unsigned char esc = (unsigned char)b->pattern[b->pos++];
                        if (esc == 'x') hi = faber_vm_parse_hex_escape(b);
                        else {
                            switch (esc) {
                            case 'n': hi = '\n'; break;
                            case 'r': hi = '\r'; break;
                            case 't': hi = '\t'; break;
                            case 'f': hi = '\f'; break;
                            case 'v': hi = '\v'; break;
                            case 'a': hi = '\a'; break;
                            case 'b': hi = 8u; break;
                            default: hi = esc; break;
                            }
                        }
                    } else {
                        size_t next_pos = b->pos;
                        hi = faber_vm_decode_utf8(b->pattern, b->pos, b->length, &next_pos);
                        b->pos = next_pos;
                    }
                    if (hi < cp) {
                        b->error = "syntax: invalid character class range";
                        return false;
                    }
                    faber_vm_add_range(b, cp, hi);
                    added_range = true;
                } else {
                    b->pos = dash_pos;
                }
            }
            if (!added_range) {
                faber_vm_add_range(b, cp, cp);
            }
        }
    }
    if (b->range_count == range_start) {
        b->error = "syntax: empty character class";
        return false;
    }
    uint32_t cid = faber_vm_finish_class(
        b, negated, (b->bits & FABER_REGEX_CASE_INSENSITIVE) != 0, range_start);
    faber_vm_emit(b, FABER_VM_CLASS, (unsigned char)b->bits, cid, 0);
    return true;
}

static inline void faber_vm_record_name(faber_vm_builder *b, size_t start, size_t end,
                                        size_t group) {
    size_t len = end - start;
    if (group <= b->recorded_groups) return;
    b->recorded_groups = group;
    for (size_t k = 0; k < b->name_count; ++k) {
        if (strlen(b->names[k].name) == len && memcmp(b->names[k].name, b->pattern + start, len) == 0) {
            b->error = "syntax: duplicate capture group name";
            return;
        }
    }
    if (b->name_count == b->name_cap) {
        size_t cap = b->name_cap == 0 ? 4 : b->name_cap * 2;
        faber_vm_name *grown = realloc(b->names, faber_collection_size_mul(cap, sizeof *grown));
        if (grown == NULL) faber_trap("out of memory");
        b->names = grown;
        b->name_cap = cap;
    }
    b->names[b->name_count++] = (faber_vm_name){
        faber_regex_copy(b->arena, b->pattern + start, len), group
    };
}

static inline bool faber_vm_parse_atom(faber_vm_builder *b) {
    unsigned char c;
    faber_vm_skip_verbose(b);
    if (b->pos >= b->length) return true;
    c = (unsigned char)b->pattern[b->pos];
    if (c == '[') {
        return faber_vm_parse_class(b);
    }
    if (c == '(') {
        if (b->pos + 1 < b->length && b->pattern[b->pos + 1] == '?') {
            if (b->pos + 2 < b->length && b->pattern[b->pos + 2] == ':') {
                unsigned saved = b->bits;
                b->pos += 3;
                if (!faber_vm_parse_alt(b)) return false;
                if (b->pos < b->length && b->pattern[b->pos] == ')') ++b->pos;
                b->bits = saved;
                return true;
            }
            if ((b->pos + 2 < b->length && b->pattern[b->pos + 2] == '<') ||
                (b->pos + 3 < b->length && b->pattern[b->pos + 2] == 'P' &&
                 b->pattern[b->pos + 3] == '<')) {
                unsigned saved = b->bits;
                size_t name_start = b->pattern[b->pos + 2] == 'P' ? b->pos + 4 : b->pos + 3;
                size_t name_end = name_start;
                size_t group = b->next_group++;
                if (group > b->max_group) b->max_group = group;
                while (name_end < b->length && b->pattern[name_end] != '>') ++name_end;
                faber_vm_record_name(b, name_start, name_end, group);
                if (b->error != NULL) return false;
                b->pos = name_end < b->length ? name_end + 1 : b->length;
                faber_vm_emit(b, FABER_VM_SAVE, 0, (uint32_t)(2u * group), 0);
                if (!faber_vm_parse_alt(b)) return false;
                if (b->pos < b->length && b->pattern[b->pos] == ')') ++b->pos;
                faber_vm_emit(b, FABER_VM_SAVE, 0, (uint32_t)(2u * group + 1u), 0);
                b->bits = saved;
                return true;
            }
            /* Inline flags (?flags) or (?flags:...) */
            {
                size_t j = b->pos + 2;
                unsigned local = b->bits;
                bool negated = false;
                while (j < b->length && b->pattern[j] != ')' && b->pattern[j] != ':') {
                    unsigned flag = 0;
                    if (b->pattern[j] == '-') { negated = true; ++j; continue; }
                    switch (b->pattern[j]) {
                    case 'i': flag = FABER_REGEX_CASE_INSENSITIVE; break;
                    case 'm': flag = FABER_REGEX_MULTILINE; break;
                    case 's': flag = FABER_REGEX_DOTALL; break;
                    case 'x': flag = FABER_REGEX_VERBOSE; break;
                    default: break;
                    }
                    if (negated) local &= ~flag;
                    else local |= flag;
                    ++j;
                }
                if (j < b->length && b->pattern[j] == ')') {
                    b->bits = local;
                    b->pos = j + 1;
                    return true;
                }
                {
                    unsigned saved = b->bits;
                    b->bits = local;
                    b->pos = j < b->length ? j + 1 : b->length;
                    if (!faber_vm_parse_alt(b)) return false;
                    if (b->pos < b->length && b->pattern[b->pos] == ')') ++b->pos;
                    b->bits = saved;
                    return true;
                }
            }
        }
        {
            unsigned saved = b->bits;
            size_t group = b->next_group++;
            if (group > b->max_group) b->max_group = group;
            ++b->pos;
            faber_vm_emit(b, FABER_VM_SAVE, 0, (uint32_t)(2u * group), 0);
            if (!faber_vm_parse_alt(b)) return false;
            if (b->pos < b->length && b->pattern[b->pos] == ')') ++b->pos;
            faber_vm_emit(b, FABER_VM_SAVE, 0, (uint32_t)(2u * group + 1u), 0);
            b->bits = saved;
            return true;
        }
    }
    if (c == '.') {
        ++b->pos;
        faber_vm_emit(b, FABER_VM_ANY, (unsigned char)b->bits, 0, 0);
        return true;
    }
    if (c == '^') {
        ++b->pos;
        faber_vm_emit(b, FABER_VM_BOL, (unsigned char)b->bits, 0, 0);
        return true;
    }
    if (c == '$') {
        ++b->pos;
        faber_vm_emit(b, FABER_VM_EOL, (unsigned char)b->bits, 0, 0);
        return true;
    }
    if (c == '\\') {
        ++b->pos;
        unsigned char esc = (unsigned char)b->pattern[b->pos++];
        if (esc == 'A') { faber_vm_emit(b, FABER_VM_TEXT_START, 0, 0, 0); return true; }
        if (esc == 'z') { faber_vm_emit(b, FABER_VM_TEXT_END, 0, 0, 0); return true; }
        if (esc == 'b') { faber_vm_emit(b, FABER_VM_WORD_BOUND, 0, 0, 0); return true; }
        if (esc == 'B') { faber_vm_emit(b, FABER_VM_NONWORD_BOUND, 0, 0, 0); return true; }
        if (esc == 'd' || esc == 'D') {
            size_t rs = b->range_count;
            faber_vm_add_range(b, '0', '9');
            uint32_t cid = faber_vm_finish_class(b, esc == 'D', false, rs);
            faber_vm_emit(b, FABER_VM_CLASS, 0, cid, 0);
            return true;
        }
        if (esc == 'w' || esc == 'W') {
            size_t rs = b->range_count;
            faber_vm_add_range(b, '0', '9');
            faber_vm_add_range(b, 'A', 'Z');
            faber_vm_add_range(b, '_', '_');
            faber_vm_add_range(b, 'a', 'z');
            uint32_t cid = faber_vm_finish_class(
                b, esc == 'W', (b->bits & FABER_REGEX_CASE_INSENSITIVE) != 0, rs);
            faber_vm_emit(b, FABER_VM_CLASS, (unsigned char)b->bits, cid, 0);
            return true;
        }
        if (esc == 's' || esc == 'S') {
            size_t rs = b->range_count;
            faber_vm_add_range(b, '\t', '\n');
            faber_vm_add_range(b, '\f', '\r');
            faber_vm_add_range(b, ' ', ' ');
            uint32_t cid = faber_vm_finish_class(b, esc == 'S', false, rs);
            faber_vm_emit(b, FABER_VM_CLASS, 0, cid, 0);
            return true;
        }
        uint32_t cp;
        if (esc == 'x') cp = faber_vm_parse_hex_escape(b);
        else {
            switch (esc) {
            case 'n': cp = '\n'; break;
            case 'r': cp = '\r'; break;
            case 't': cp = '\t'; break;
            case 'f': cp = '\f'; break;
            case 'v': cp = '\v'; break;
            case 'a': cp = '\a'; break;
            default: cp = esc; break;
            }
        }
        faber_vm_emit(b, FABER_VM_CHAR, (unsigned char)b->bits, cp, 0);
        return true;
    }
    {
        size_t next_pos = b->pos;
        uint32_t cp = faber_vm_decode_utf8(b->pattern, b->pos, b->length, &next_pos);
        b->pos = next_pos;
        faber_vm_emit(b, FABER_VM_CHAR, (unsigned char)b->bits, cp, 0);
        return true;
    }
}

static inline void faber_vm_wrap_star(faber_vm_builder *b, size_t atom_start, bool lazy) {
    uint32_t after_split = (uint32_t)(b->insn_count + 2u);
    uint32_t body_start = (uint32_t)(atom_start + 1u);
    faber_vm_insert(b, atom_start,
                    (faber_vm_insn){FABER_VM_SPLIT, 0,
                                    lazy ? after_split : body_start,
                                    lazy ? body_start : after_split});
    faber_vm_emit(b, FABER_VM_SPLIT, 0,
                  lazy ? after_split : body_start,
                  lazy ? body_start : after_split);
}

static inline void faber_vm_wrap_plus(faber_vm_builder *b, size_t atom_start, bool lazy) {
    uint32_t after = (uint32_t)(b->insn_count + 1u);
    faber_vm_emit(b, FABER_VM_SPLIT, 0,
                  lazy ? after : (uint32_t)atom_start,
                  lazy ? (uint32_t)atom_start : after);
}

static inline void faber_vm_wrap_opt(faber_vm_builder *b, size_t atom_start, bool lazy) {
    uint32_t after = (uint32_t)(b->insn_count + 1u);
    faber_vm_insert(b, atom_start,
                    (faber_vm_insn){FABER_VM_SPLIT, 0,
                                    lazy ? after : (uint32_t)(atom_start + 1u),
                                    lazy ? (uint32_t)(atom_start + 1u) : after});
}

static inline bool faber_vm_parse_quant(faber_vm_builder *b) {
    size_t atom_src_start, atom_insn_start, atom_start_group, atom_end_group;
    unsigned atom_start_bits;
    faber_vm_skip_verbose(b);
    atom_src_start = b->pos;
    atom_insn_start = b->insn_count;
    atom_start_bits = b->bits;
    atom_start_group = b->next_group;
    if (!faber_vm_parse_atom(b)) return false;
    atom_end_group = b->next_group;
    if (b->insn_count == atom_insn_start) return true; /* inline flag group (?i) */
    faber_vm_skip_verbose(b);
    if (b->pos >= b->length) return true;
    {
        unsigned char q = (unsigned char)b->pattern[b->pos];
        bool lazy = false;
        if (q == '*') {
            ++b->pos;
            faber_vm_skip_verbose(b);
            if (b->pos < b->length && b->pattern[b->pos] == '?') { lazy = true; ++b->pos; }
            faber_vm_wrap_star(b, atom_insn_start, lazy);
        } else if (q == '+') {
            ++b->pos;
            faber_vm_skip_verbose(b);
            if (b->pos < b->length && b->pattern[b->pos] == '?') { lazy = true; ++b->pos; }
            faber_vm_wrap_plus(b, atom_insn_start, lazy);
        } else if (q == '?') {
            ++b->pos;
            faber_vm_skip_verbose(b);
            if (b->pos < b->length && b->pattern[b->pos] == '?') { lazy = true; ++b->pos; }
            faber_vm_wrap_opt(b, atom_insn_start, lazy);
        } else if (q == '{') {
            size_t j = b->pos + 1;
            unsigned lower = 0, upper = 0;
            bool has_comma = false, has_upper = false;
            size_t quant_end, k;
            while (j < b->length && b->pattern[j] >= '0' && b->pattern[j] <= '9') {
                lower = lower * 10u + (unsigned)(b->pattern[j++] - '0');
            }
            if (j < b->length && b->pattern[j] == ',') {
                has_comma = true;
                ++j;
                if (j < b->length && b->pattern[j] >= '0' && b->pattern[j] <= '9') {
                    has_upper = true;
                    while (j < b->length && b->pattern[j] >= '0' && b->pattern[j] <= '9') {
                        upper = upper * 10u + (unsigned)(b->pattern[j++] - '0');
                    }
                }
            }
            quant_end = j + 1; /* past '}' */
            b->pos = quant_end;
            faber_vm_skip_verbose(b);
            if (b->pos < b->length && b->pattern[b->pos] == '?') {
                lazy = true;
                quant_end = b->pos + 1;
            }
            if (lower == 0) {
                b->insn_count = atom_insn_start;
                if (has_comma && !has_upper) {
                    b->pos = atom_src_start;
                    b->bits = atom_start_bits;
                    b->next_group = atom_start_group;
                    if (!faber_vm_parse_atom(b)) return false;
                    faber_vm_wrap_star(b, atom_insn_start, lazy);
                } else if (has_upper) {
                    for (k = 0; k < upper; ++k) {
                        size_t opt_start = b->insn_count;
                        b->pos = atom_src_start;
                        b->bits = atom_start_bits;
                        b->next_group = atom_start_group;
                        if (!faber_vm_parse_atom(b)) return false;
                        faber_vm_wrap_opt(b, opt_start, lazy);
                    }
                }
            } else {
                size_t last_start = atom_insn_start;
                for (k = 1; k < lower; ++k) {
                    last_start = b->insn_count;
                    b->pos = atom_src_start;
                    b->bits = atom_start_bits;
                    b->next_group = atom_start_group;
                    if (!faber_vm_parse_atom(b)) return false;
                }
                if (has_comma && !has_upper) {
                    faber_vm_wrap_plus(b, last_start, lazy);
                } else if (has_upper && upper > lower) {
                    for (k = lower; k < upper; ++k) {
                        size_t opt_start = b->insn_count;
                        b->pos = atom_src_start;
                        b->bits = atom_start_bits;
                        b->next_group = atom_start_group;
                        if (!faber_vm_parse_atom(b)) return false;
                        faber_vm_wrap_opt(b, opt_start, lazy);
                    }
                }
            }
            b->pos = quant_end;
            b->next_group = atom_end_group;
        }
    }
    return true;
}

static inline bool faber_vm_parse_concat(faber_vm_builder *b) {
    for (;;) {
        faber_vm_skip_verbose(b);
        if (b->pos >= b->length) break;
        if (b->pattern[b->pos] == ')' || b->pattern[b->pos] == '|') break;
        if (!faber_vm_parse_quant(b)) return false;
    }
    return true;
}

static inline bool faber_vm_parse_alt(faber_vm_builder *b) {
    size_t branch_start = b->insn_count;
    if (!faber_vm_parse_concat(b)) return false;
    while (b->pos < b->length && b->pattern[b->pos] == '|') {
        ++b->pos;
        size_t second_start = b->insn_count + 1u; /* after inserted SPLIT */
        faber_vm_insert(b, branch_start,
                        (faber_vm_insn){FABER_VM_SPLIT, 0,
                                        (uint32_t)(branch_start + 1u),
                                        (uint32_t)(second_start + 1u)});
        uint32_t jmp_idx = faber_vm_emit(b, FABER_VM_JUMP, 0, 0, 0);
        b->insns[branch_start].target2 = (uint32_t)b->insn_count;
        if (!faber_vm_parse_concat(b)) return false;
        b->insns[jmp_idx].target1 = (uint32_t)b->insn_count;
    }
    return true;
}

static inline const faber_vm_prog *faber_vm_compile(faber_arena *arena, const char *pattern,
                                                    const char *flags, const char **error) {
    faber_vm_builder b = {0};
    faber_vm_prog *prog;
    b.pattern = pattern;
    b.length = strlen(pattern);
    b.next_group = 1;
    b.arena = arena;
    for (size_t k = 0; flags[k] != '\0'; ++k) {
        switch (flags[k]) {
        case 'i': b.bits |= FABER_REGEX_CASE_INSENSITIVE; break;
        case 'm': b.bits |= FABER_REGEX_MULTILINE; break;
        case 's': b.bits |= FABER_REGEX_DOTALL; break;
        case 'x': b.bits |= FABER_REGEX_VERBOSE; break;
        default: break;
        }
    }
    if (!faber_vm_parse_alt(&b)) {
        *error = b.error;
        free(b.insns); free(b.classes); free(b.ranges); free(b.names);
        return NULL;
    }
    faber_vm_emit(&b, FABER_VM_MATCH, 0, 0, 0);
    prog = faber_alloc(arena, sizeof *prog);
    prog->insn_count = b.insn_count;
    prog->insns = faber_alloc(arena, faber_collection_size_mul(b.insn_count, sizeof *prog->insns));
    memcpy(prog->insns, b.insns, b.insn_count * sizeof *prog->insns);
    prog->class_count = b.class_count;
    if (b.class_count > 0) {
        prog->classes = faber_alloc(
            arena, faber_collection_size_mul(b.class_count, sizeof *prog->classes));
        memcpy(prog->classes, b.classes, b.class_count * sizeof *prog->classes);
    }
    prog->range_count = b.range_count;
    if (b.range_count > 0) {
        prog->ranges = faber_alloc(
            arena, faber_collection_size_mul(b.range_count, sizeof *prog->ranges));
        memcpy(prog->ranges, b.ranges, b.range_count * sizeof *prog->ranges);
    }
    prog->name_count = b.name_count;
    if (b.name_count > 0) {
        prog->names = faber_alloc(
            arena, faber_collection_size_mul(b.name_count, sizeof *prog->names));
        memcpy(prog->names, b.names, b.name_count * sizeof *prog->names);
    }
    prog->group_count = 1u + b.max_group;
    free(b.insns); free(b.classes); free(b.ranges); free(b.names);
    return prog;
}

static inline bool faber_vm_char_matches_icase(uint32_t cp, uint32_t target) {
    uint32_t cur = cp;
    if (cur == target) return true;
    for (;;) {
        cur = faber_vm_fold_next(cur);
        if (cur == target) return true;
        if (cur == cp) return false;
    }
}

static inline bool faber_vm_class_matches(const faber_vm_prog *prog, uint32_t cid, uint32_t cp) {
    const faber_vm_class *cls = &prog->classes[cid];
    bool hit = false;
    uint32_t cur = cp;
    for (;;) {
        for (uint32_t k = 0; k < cls->range_count; ++k) {
            faber_vm_range r = prog->ranges[cls->range_start + k];
            if (cur >= r.lo && cur <= r.hi) {
                hit = true;
                break;
            }
        }
        if (hit || !cls->case_insensitive) break;
        cur = faber_vm_fold_next(cur);
        if (cur == cp) break;
    }
    return cls->negated ? !hit : hit;
}

static inline void faber_vm_add_thread(const faber_vm_prog *prog, const char *text, size_t length,
                                       size_t pos, uint32_t pc, regoff_t *slots, size_t nslots,
                                       uint32_t *list_pcs, regoff_t *list_slots, size_t *list_count,
                                       uint32_t *visited, uint32_t gen) {
    faber_vm_insn insn;
    if (visited[pc] == gen) return;
    visited[pc] = gen;
    insn = prog->insns[pc];
    switch (insn.op) {
    case FABER_VM_JUMP:
        faber_vm_add_thread(prog, text, length, pos, insn.target1, slots, nslots,
                            list_pcs, list_slots, list_count, visited, gen);
        break;
    case FABER_VM_SPLIT:
        faber_vm_add_thread(prog, text, length, pos, insn.target1, slots, nslots,
                            list_pcs, list_slots, list_count, visited, gen);
        faber_vm_add_thread(prog, text, length, pos, insn.target2, slots, nslots,
                            list_pcs, list_slots, list_count, visited, gen);
        break;
    case FABER_VM_SAVE:
        if (nslots > 0) {
            regoff_t prev = slots[insn.target1];
            slots[insn.target1] = (regoff_t)pos;
            faber_vm_add_thread(prog, text, length, pos, pc + 1u, slots, nslots,
                                list_pcs, list_slots, list_count, visited, gen);
            slots[insn.target1] = prev;
        } else {
            faber_vm_add_thread(prog, text, length, pos, pc + 1u, slots, nslots,
                                list_pcs, list_slots, list_count, visited, gen);
        }
        break;
    case FABER_VM_BOL:
        if (pos == 0 || ((insn.flags & FABER_REGEX_MULTILINE) != 0 && text[pos - 1] == '\n')) {
            faber_vm_add_thread(prog, text, length, pos, pc + 1u, slots, nslots,
                                list_pcs, list_slots, list_count, visited, gen);
        }
        break;
    case FABER_VM_EOL:
        if (pos == length || ((insn.flags & FABER_REGEX_MULTILINE) != 0 && text[pos] == '\n')) {
            faber_vm_add_thread(prog, text, length, pos, pc + 1u, slots, nslots,
                                list_pcs, list_slots, list_count, visited, gen);
        }
        break;
    case FABER_VM_TEXT_START:
        if (pos == 0) {
            faber_vm_add_thread(prog, text, length, pos, pc + 1u, slots, nslots,
                                list_pcs, list_slots, list_count, visited, gen);
        }
        break;
    case FABER_VM_TEXT_END:
        if (pos == length) {
            faber_vm_add_thread(prog, text, length, pos, pc + 1u, slots, nslots,
                                list_pcs, list_slots, list_count, visited, gen);
        }
        break;
    case FABER_VM_WORD_BOUND:
    case FABER_VM_NONWORD_BOUND: {
        unsigned char prev_c = pos > 0 ? (unsigned char)text[pos - 1] : 0;
        unsigned char curr_c = pos < length ? (unsigned char)text[pos] : 0;
        bool prev_w = pos > 0 && ((prev_c >= 'A' && prev_c <= 'Z') ||
                                  (prev_c >= 'a' && prev_c <= 'z') ||
                                  (prev_c >= '0' && prev_c <= '9') || prev_c == '_');
        bool curr_w = pos < length && ((curr_c >= 'A' && curr_c <= 'Z') ||
                                       (curr_c >= 'a' && curr_c <= 'z') ||
                                       (curr_c >= '0' && curr_c <= '9') || curr_c == '_');
        bool is_bound = prev_w != curr_w;
        if (insn.op == FABER_VM_WORD_BOUND ? is_bound : !is_bound) {
            faber_vm_add_thread(prog, text, length, pos, pc + 1u, slots, nslots,
                                list_pcs, list_slots, list_count, visited, gen);
        }
        break;
    }
    default: {
        size_t idx = (*list_count)++;
        list_pcs[idx] = pc;
        if (nslots > 0) memcpy(list_slots + idx * nslots, slots, nslots * sizeof *slots);
        break;
    }
    }
}

static inline bool faber_vm_exec(const faber_vm_prog *prog, const char *text, size_t length,
                                 size_t search_start, regmatch_t *out_groups) {
    size_t ninsns = prog->insn_count;
    size_t nslots = out_groups != NULL ? 2u * prog->group_count : 0u;
    uint32_t *clist_pcs = malloc(ninsns * sizeof *clist_pcs);
    uint32_t *nlist_pcs = malloc(ninsns * sizeof *nlist_pcs);
    uint32_t *visited = calloc(ninsns, sizeof *visited);
    regoff_t *clist_slots = nslots > 0 ? malloc(ninsns * nslots * sizeof *clist_slots) : NULL;
    regoff_t *nlist_slots = nslots > 0 ? malloc(ninsns * nslots * sizeof *nlist_slots) : NULL;
    regoff_t *work_slots = nslots > 0 ? malloc(nslots * sizeof *work_slots) : NULL;
    regoff_t *best_slots = nslots > 0 ? malloc(nslots * sizeof *best_slots) : NULL;
    size_t clist_count = 0, nlist_count = 0;
    uint32_t gen = 1;
    bool matched = false;
    size_t pos = search_start;
    if (clist_pcs == NULL || nlist_pcs == NULL || visited == NULL ||
        (nslots > 0 && (clist_slots == NULL || nlist_slots == NULL ||
                        work_slots == NULL || best_slots == NULL))) {
        free(clist_pcs); free(nlist_pcs); free(visited);
        free(clist_slots); free(nlist_slots); free(work_slots); free(best_slots);
        faber_trap("regex matcher allocation failed");
    }
    for (size_t s = 0; s < nslots; ++s) best_slots[s] = -1;
    while (pos <= length) {
        size_t next_pos = pos < length ? pos : length;
        uint32_t cp = pos < length ? faber_vm_decode_utf8(text, pos, length, &next_pos) : 0;
        if (!matched) {
            for (size_t s = 0; s < nslots; ++s) work_slots[s] = -1;
            if (nslots > 0) work_slots[0] = (regoff_t)pos;
            faber_vm_add_thread(prog, text, length, pos, 0, work_slots, nslots,
                                clist_pcs, clist_slots, &clist_count, visited, gen);
        }
        nlist_count = 0;
        for (size_t t = 0; t < clist_count; ++t) {
            uint32_t pc = clist_pcs[t];
            faber_vm_insn insn = prog->insns[pc];
            regoff_t *tslots = nslots > 0 ? clist_slots + t * nslots : NULL;
            if (insn.op == FABER_VM_MATCH) {
                matched = true;
                if (nslots == 0) break;
                memcpy(best_slots, tslots, nslots * sizeof *best_slots);
                best_slots[1] = (regoff_t)pos;
                break;
            }
            if (pos >= length) continue;
            bool ok = false;
            if (insn.op == FABER_VM_CHAR) {
                if ((insn.flags & FABER_REGEX_CASE_INSENSITIVE) != 0) {
                    ok = faber_vm_char_matches_icase(cp, insn.target1);
                } else {
                    ok = cp == insn.target1;
                }
            } else if (insn.op == FABER_VM_ANY) {
                ok = (insn.flags & FABER_REGEX_DOTALL) != 0 || cp != '\n';
            } else if (insn.op == FABER_VM_CLASS) {
                ok = faber_vm_class_matches(prog, insn.target1, cp);
            }
            if (ok) {
                faber_vm_add_thread(prog, text, length, next_pos, pc + 1u, tslots, nslots,
                                    nlist_pcs, nlist_slots, &nlist_count, visited, gen + 1u);
            }
        }
        if (matched && nslots == 0) break;
        if (pos == length) break;
        if (matched && nlist_count == 0) break;
        {
            uint32_t *tp = clist_pcs; clist_pcs = nlist_pcs; nlist_pcs = tp;
            regoff_t *ts = clist_slots; clist_slots = nlist_slots; nlist_slots = ts;
            clist_count = nlist_count;
            ++gen;
            if (gen >= UINT32_MAX - 2u) {
                memset(visited, 0, ninsns * sizeof *visited);
                gen = 1;
            }
        }
        pos = next_pos;
    }
    if (matched && out_groups != NULL) {
        for (size_t g = 0; g < prog->group_count; ++g) {
            out_groups[g].rm_so = best_slots[2u * g];
            out_groups[g].rm_eo = best_slots[2u * g + 1u];
        }
    }
    free(clist_pcs); free(nlist_pcs); free(visited);
    free(clist_slots); free(nlist_slots); free(work_slots); free(best_slots);
    return matched;
}

static inline faber_regex *faber_regex_literal(faber_arena *arena, const char *pattern,
                                                const char *flags) {
    const char *error = NULL;
    unsigned options = 0;
    const char *translated = faber_regex_scan(arena, pattern, flags, &options, &error);
    const faber_vm_prog *vm = NULL;
    faber_regex *value = faber_alloc(arena, sizeof *value);
    size_t pattern_length = strlen(pattern), flags_length = strlen(flags);
    value->pattern = faber_regex_copy(arena, pattern, pattern_length);
    value->flags = faber_regex_copy(arena, flags, flags_length);
    value->translated = translated;
    if (translated != NULL) {
        vm = faber_vm_compile(arena, value->pattern, value->flags, &error);
        if (vm == NULL) value->translated = NULL;
    }
    /* Preserve a malformed literal as a value. The scanner's diagnosis stays
       with the carrier for a matcher, rather than rejecting a check-only use. */
    value->error = value->translated == NULL ? error : NULL;
    value->options = options;
    value->vm = vm;
    return value;
}

static inline const char *faber_regex_display(const faber_regex *value) {
    return value->pattern;
}

static inline faber_regex *faber_regex_from_text(faber_arena *arena, const char *pattern) {
    const char *error = NULL;
    unsigned options = 0;
    const char *translated = faber_regex_scan(arena, pattern, "", &options, &error);
    const faber_vm_prog *vm = NULL;
    faber_regex *value;
    value = faber_alloc(arena, sizeof *value);
    value->pattern = faber_regex_copy(arena, pattern, strlen(pattern));
    value->flags = "";
    value->translated = translated;
    if (translated != NULL) {
        vm = faber_vm_compile(arena, value->pattern, value->flags, &error);
        if (vm == NULL) value->translated = NULL;
    }
    /* Retain scanner diagnostics until a matcher consumes the carrier. */
    value->error = value->translated == NULL ? error : NULL;
    value->options = options;
    value->vm = vm;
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
    if (index < 0 || (size_t)index >= match->group_count) return NULL;
    return faber_match_posix_group(arena, match, (size_t)index);
}

static inline faber_text faber_match_named(faber_arena *arena, const faber_regex *regex,
                                            const faber_match *match, const char *name) {
    const faber_vm_prog *prog;
    if (regex == NULL || regex->vm == NULL || name == NULL) return NULL;
    prog = regex->vm;
    for (size_t k = 0; k < prog->name_count; ++k) {
        if (strcmp(prog->names[k].name, name) == 0) {
            return faber_match_posix_group(arena, match, prog->names[k].group);
        }
    }
    return NULL;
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
    if (value->error != NULL || value->translated == NULL || value->vm == NULL) {
        faber_trap("regex syntax error");
    }
}

static inline bool faber_regex_matches(const faber_regex *value, const char *text) {
    faber_regex_validate(value);
    return faber_vm_exec(value->vm, text, strlen(text), 0, NULL);
}

static inline faber_match *faber_regex_find(faber_arena *arena, const faber_regex *value,
                                            faber_text text) {
    size_t group_count;
    regmatch_t *groups;
    faber_match *found;
    faber_regex_validate(value);
    group_count = value->vm->group_count;
    groups = faber_alloc(arena, faber_collection_size_mul(group_count, sizeof *groups));
    if (!faber_vm_exec(value->vm, text, strlen(text), 0, groups)) return NULL;
    found = faber_alloc(arena, sizeof *found);
    found->input = text;
    found->regex = value;
    found->groups = groups;
    found->group_count = group_count;
    return found;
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
    size_t group_count, group_bytes, length = strlen(text), search = 0;
    size_t previous_nonempty_end = SIZE_MAX;
    regmatch_t *groups;
    faber_list_match *matches = faber_list_match_new(arena, 0);
    faber_regex_validate(value);
    group_count = value->vm->group_count;
    group_bytes = faber_collection_size_mul(group_count, sizeof *groups);
    groups = malloc(group_bytes);
    if (groups == NULL) faber_trap("regex matcher allocation failed");
    while (search <= length) {
        size_t start, end;
        if (!faber_vm_exec(value->vm, text, length, search, groups)) break;
        start = (size_t)groups[0].rm_so;
        end = (size_t)groups[0].rm_eo;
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
    return matches;
}

/* Split keeps edge and adjacent empty pieces, ignores capture groups, and treats
   empty matches as separators only once per Unicode scalar boundary. */
static inline faber_list_text *faber_regex_split(faber_arena *arena,
                                                  const faber_regex *value,
                                                  faber_text text) {
    faber_list_text *pieces = faber_list_text_new(arena, 0);
    size_t length = strlen(text), search = 0, last = 0, group_count;
    size_t previous_nonempty_end = SIZE_MAX;
    regmatch_t *groups;
    faber_regex_validate(value);
    group_count = value->vm->group_count;
    groups = malloc(faber_collection_size_mul(group_count, sizeof *groups));
    if (groups == NULL) faber_trap("regex matcher allocation failed");
    while (search <= length) {
        size_t start, end;
        if (!faber_vm_exec(value->vm, text, length, search, groups)) break;
        start = (size_t)groups[0].rm_so;
        end = (size_t)groups[0].rm_eo;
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
    free(groups);
    faber_list_text_push(arena, pieces,
                         faber_text_copy(arena, text + last, length - last));
    return pieces;
}

static inline faber_text faber_regex_replace(faber_arena *arena, const faber_regex *value,
                                              faber_text input, faber_text replacement) {
    size_t group_count, length = strlen(input), search = 0, last = 0;
    size_t previous_nonempty_end = SIZE_MAX;
    regmatch_t *groups;
    faber_regex_builder output = {0};
    faber_regex_validate(value);
    group_count = value->vm->group_count;
    groups = malloc(faber_collection_size_mul(group_count, sizeof *groups));
    if (groups == NULL) faber_trap("out of memory");
    while (search <= length) {
        size_t start, end;
        if (!faber_vm_exec(value->vm, input, length, search, groups)) break;
        start = (size_t)groups[0].rm_so;
        end = (size_t)groups[0].rm_eo;
        if (start == end && start == previous_nonempty_end) {
            if (start == length) break;
            search = faber_regex_next_codepoint(input, start, length);
            continue;
        }
        faber_regex_builder_match(&output, input, last, start);
        faber_regex_builder_append(&output, replacement, strlen(replacement));
        last = end;
        if (start == end) {
            previous_nonempty_end = SIZE_MAX;
            if (end == length) break;
            search = faber_regex_next_codepoint(input, end, length);
        } else {
            previous_nonempty_end = end;
            search = end;
        }
    }
    faber_regex_builder_match(&output, input, last, length);
    {
        const char *bytes = output.bytes == NULL ? "" : output.bytes;
        faber_text result = faber_text_make(arena, bytes, output.length,
                                            faber_text_count_cps(bytes, output.length));
        free(output.bytes); free(groups);
        return result;
    }
}

static inline faber_text faber_regex_replace_each(faber_arena *arena, const faber_regex *value,
                                                   faber_text input, faber_fn replacer) {
    typedef faber_text (*faber_replacer)(faber_arena *, void *, faber_match *);
    size_t group_count, length = strlen(input), search = 0, last = 0;
    size_t previous_nonempty_end = SIZE_MAX;
    regmatch_t *groups;
    faber_regex_builder output = {0};
    faber_regex_validate(value);
    group_count = value->vm->group_count;
    groups = malloc(faber_collection_size_mul(group_count, sizeof *groups));
    if (groups == NULL) faber_trap("out of memory");
    while (search <= length) {
        size_t start, end;
        if (!faber_vm_exec(value->vm, input, length, search, groups)) break;
        start = (size_t)groups[0].rm_so;
        end = (size_t)groups[0].rm_eo;
        if (start == end && start == previous_nonempty_end) {
            if (start == length) break;
            search = faber_regex_next_codepoint(input, start, length);
            continue;
        }
        faber_regex_builder_match(&output, input, last, start);
        {
            faber_match found = {input, value, groups, group_count};
            faber_text replacement = ((faber_replacer)replacer.code)(arena, replacer.env, &found);
            if (replacement == NULL) {
                free(groups); free(output.bytes);
                faber_trap("regex replacement closure returned no text");
            }
            faber_regex_builder_append(&output, replacement, strlen(replacement));
        }
        last = end;
        if (start == end) {
            previous_nonempty_end = SIZE_MAX;
            if (end == length) break;
            search = faber_regex_next_codepoint(input, end, length);
        } else {
            previous_nonempty_end = end;
            search = end;
        }
    }
    faber_regex_builder_match(&output, input, last, length);
    {
        const char *bytes = output.bytes == NULL ? "" : output.bytes;
        faber_text result = faber_text_make(arena, bytes, output.length,
                                            faber_text_count_cps(bytes, output.length));
        free(output.bytes); free(groups);
        return result;
    }
}

#endif /* FABER_REGEX_H */
