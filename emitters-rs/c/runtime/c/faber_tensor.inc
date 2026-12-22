#define FABER_TENSOR_INLINE static inline __attribute__((unused))
#define FABER_TENSOR(NAME, ELEM)                                                       \
    typedef struct faber_tensor_##NAME##_storage {                                    \
        size_t references;                                                            \
        size_t rank;                                                                  \
        size_t length; /* product(shape), with rank zero equal to one */               \
        size_t data_length;                                                           \
        int64_t *shape;                                                               \
        size_t offset;                                                               \
        size_t *strides;                                                             \
        struct faber_tensor_##NAME##_storage *owner;                                 \
        ELEM *data;                                                                   \
    } faber_tensor_##NAME##_storage;                                                  \
    typedef struct faber_tensor_##NAME {                                              \
        faber_tensor_##NAME##_storage *storage;                                       \
    } faber_tensor_##NAME;                                                            \
    FABER_TENSOR_INLINE size_t faber_tensor_##NAME##_shape_count(                     \
        int64_t rank, const int64_t *shape) {                                         \
        size_t count = 1;                                                             \
        int64_t axis;                                                                 \
        if (rank < 0 || (rank > 0 && shape == NULL) ||                               \
            (uintmax_t)rank > (uintmax_t)SIZE_MAX / sizeof(int64_t)) {                \
            faber_trap("tensor create invalid shape");                                 \
        }                                                                             \
        for (axis = 0; axis < rank; axis++) {                                         \
            uint64_t dimension;                                                       \
            if (shape[axis] < 0) {                                                    \
                faber_trap("tensor shape dimension must be non-negative");           \
            }                                                                         \
            dimension = (uint64_t)shape[axis];                                       \
            if ((uint64_t)(size_t)dimension != dimension ||                          \
                (dimension != 0 && count > SIZE_MAX / (size_t)dimension)) {           \
                faber_trap("tensor element count overflow");                         \
            }                                                                         \
            count *= (size_t)dimension;                                               \
        }                                                                             \
        if (count > (size_t)INT64_MAX) {                                              \
            faber_trap("tensor element count overflow");                             \
        }                                                                             \
        return count;                                                                 \
    }                                                                                 \
    FABER_TENSOR_INLINE faber_tensor_##NAME##_storage *                              \
    faber_tensor_##NAME##_storage_new(int64_t data_length, const ELEM *data,          \
        int64_t rank, const int64_t *shape, bool allow_empty) {                       \
        size_t count = faber_tensor_##NAME##_shape_count(rank, shape);                \
        size_t shape_bytes = (size_t)rank * sizeof(int64_t);                          \
        size_t data_bytes;                                                            \
        bool zero_fill = allow_empty && data_length == 0 && data == NULL;              \
        faber_tensor_##NAME##_storage *storage;                                      \
        if (zero_fill) {                                                              \
            data_length = (int64_t)count;                                             \
        }                                                                             \
        if (data_length < 0 || (uint64_t)data_length != (uint64_t)count) {             \
            char message[128];                                                        \
            snprintf(message, sizeof message,                                         \
                     "tensor conversion expected %zu elements, got %" PRId64,         \
                     count, data_length);                                             \
            faber_trap(message);                                                      \
        }                                                                             \
        if (data_length > 0 && data == NULL && !zero_fill) {                          \
            char message[128];                                                        \
            snprintf(message, sizeof message,                                         \
                     "tensor conversion expected %zu elements, got 0", count);        \
            faber_trap(message);                                                      \
        }                                                                             \
        if ((uintmax_t)data_length > (uintmax_t)SIZE_MAX / sizeof(ELEM)) {             \
            faber_trap("tensor element count overflow");                             \
        }                                                                             \
        storage = malloc(sizeof *storage);                                            \
        if (storage == NULL) {                                                        \
            faber_trap("out of memory");                                              \
        }                                                                             \
        storage->references = 1;                                                      \
        storage->rank = (size_t)rank;                                                 \
        storage->length = count;                                                      \
        storage->data_length = (size_t)data_length;                                   \
        storage->offset = 0;                                                         \
        storage->strides = NULL;                                                     \
        storage->owner = NULL;                                                       \
        storage->shape = shape_bytes == 0 ? NULL : malloc(shape_bytes);               \
        storage->data = NULL;                                                         \
        if (shape_bytes != 0 && storage->shape == NULL) {                             \
            free(storage);                                                            \
            faber_trap("out of memory");                                              \
        }                                                                             \
        if (shape_bytes != 0) {                                                       \
            memcpy(storage->shape, shape, shape_bytes);                               \
        }                                                                             \
        data_bytes = (size_t)data_length * sizeof(ELEM);                              \
        if (data_bytes != 0) {                                                        \
            if (zero_fill) {                                                          \
                storage->data = calloc(data_bytes, 1);                                \
            } else {                                                                  \
                storage->data = malloc(data_bytes);                                   \
            }                                                                         \
            if (storage->data == NULL) {                                              \
                free(storage->shape);                                                \
                free(storage);                                                       \
                faber_trap("out of memory");                                          \
            }                                                                         \
            if (!zero_fill) {                                                         \
                memcpy(storage->data, data, data_bytes);                              \
            }                                                                         \
        }                                                                             \
        return storage;                                                               \
    }                                                                                 \
    FABER_TENSOR_INLINE faber_tensor_##NAME faber_tensor_##NAME##_empty_shape(         \
        int64_t rank, const int64_t *shape) {                                         \
        faber_tensor_##NAME result;                                                   \
        result.storage = faber_tensor_##NAME##_storage_new(                           \
            0, NULL, rank, shape, true);                                              \
        return result;                                                                \
    }                                                                                 \
    FABER_TENSOR_INLINE faber_tensor_##NAME faber_tensor_##NAME##_filled_shape(        \
        int64_t rank, const int64_t *shape, ELEM value) {                            \
        size_t count = faber_tensor_##NAME##_shape_count(rank, shape);                \
        size_t index;                                                                 \
        ELEM *data = NULL;                                                            \
        faber_tensor_##NAME result;                                                   \
        if (count > SIZE_MAX / sizeof(ELEM)) {                                       \
            faber_trap("tensor element count overflow");                             \
        }                                                                             \
        if (count != 0) {                                                             \
            data = malloc(count * sizeof(ELEM));                                     \
            if (data == NULL) {                                                       \
                faber_trap("out of memory");                                          \
            }                                                                         \
            for (index = 0; index < count; index++) {                                \
                data[index] = value;                                                  \
            }                                                                         \
        }                                                                             \
        result.storage = faber_tensor_##NAME##_storage_new(                           \
            (int64_t)count, data, rank, shape, false);                                \
        free(data);                                                                   \
        return result;                                                                \
    }                                                                                 \
    /* Logical indices are mapped through a view's absolute offset and strides. */             \
    FABER_TENSOR_INLINE ELEM *faber_tensor_##NAME##_cell(                             \
        faber_tensor_##NAME##_storage *storage, size_t index) {                       \
        size_t physical = storage->offset;                                            \
        size_t axis = storage->rank;                                                  \
        if (storage->strides == NULL) {                                               \
            return &storage->data[physical + index];                                 \
        }                                                                             \
        while (axis != 0) {                                                           \
            size_t dimension;                                                         \
            axis--;                                                                   \
            dimension = (size_t)storage->shape[axis];                                \
            physical += (index % dimension) * storage->strides[axis];                \
            index /= dimension;                                                       \
        }                                                                             \
        return &storage->data[physical];                                              \
    }                                                                                 \
    FABER_TENSOR_INLINE void faber_tensor_##NAME##_fill(                              \
        faber_tensor_##NAME tensor, ELEM value) {                                     \
        size_t index;                                                                 \
        if (tensor.storage == NULL) {                                                 \
            faber_trap("tensor fill missing storage");                            \
        }                                                                             \
        for (index = 0; index < tensor.storage->data_length; index++) {                \
            *faber_tensor_##NAME##_cell(tensor.storage, index) = value;               \
        }                                                                             \
    }                                                                                 \
    FABER_TENSOR_INLINE faber_tensor_##NAME faber_tensor_##NAME##_empty(void) {        \
        return faber_tensor_##NAME##_empty_shape(0, NULL);                            \
    }                                                                                 \
    FABER_TENSOR_INLINE faber_tensor_##NAME faber_tensor_##NAME##_from(                \
        int64_t data_length, const ELEM *data, int64_t rank, const int64_t *shape) {   \
        faber_tensor_##NAME result;                                                   \
        result.storage = faber_tensor_##NAME##_storage_new(                           \
            data_length, data, rank, shape, false);                                   \
        return result;                                                                \
    }                                                                                 \
    /* A fresh handle over copied cells and shape: the source storage keeps its        \
     * reference, so the copy is released without touching the source. A null          \
     * handle copies to null, as retain does. */                                        \
    FABER_TENSOR_INLINE faber_tensor_##NAME faber_tensor_##NAME##_copy(                \
        faber_tensor_##NAME tensor) {                                                  \
        faber_tensor_##NAME result;                                                   \
        size_t index;                                                                 \
        if (tensor.storage == NULL) {                                                 \
            result.storage = NULL;                                                    \
            return result;                                                            \
        }                                                                             \
        result = faber_tensor_##NAME##_empty_shape(                                   \
            (int64_t)tensor.storage->rank, tensor.storage->shape);                    \
        for (index = 0; index < tensor.storage->data_length; index++) {               \
            result.storage->data[index] = *faber_tensor_##NAME##_cell(                 \
                tensor.storage, index);                                               \
        }                                                                             \
        return result;                                                                \
    }                                                                                 \
    FABER_TENSOR_INLINE int64_t faber_tensor_##NAME##_length(                         \
        faber_tensor_##NAME tensor) {                                                 \
        return tensor.storage == NULL ? 0 : (int64_t)tensor.storage->length;           \
    }                                                                                 \
    FABER_TENSOR_INLINE int64_t faber_tensor_##NAME##_rank(                           \
        faber_tensor_##NAME tensor) {                                                 \
        return tensor.storage == NULL ? 0 : (int64_t)tensor.storage->rank;             \
    }                                                                                 \
    FABER_TENSOR_INLINE const int64_t *faber_tensor_##NAME##_shape(                   \
        faber_tensor_##NAME tensor) {                                                 \
        return tensor.storage == NULL ? NULL : tensor.storage->shape;                  \
    }                                                                                 \
    FABER_TENSOR_INLINE const ELEM *faber_tensor_##NAME##_data(                       \
        faber_tensor_##NAME tensor) {                                                 \
        size_t axis, expected = 1;                                                    \
        if (tensor.storage == NULL || tensor.storage->data == NULL) return NULL;      \
        if (tensor.storage->strides != NULL && tensor.storage->length != 0) {        \
            axis = tensor.storage->rank;                                              \
            while (axis != 0) {                                                       \
                size_t dimension;                                                     \
                axis--;                                                               \
                dimension = (size_t)tensor.storage->shape[axis];                      \
                if (dimension > 1 && tensor.storage->strides[axis] != expected)      \
                    faber_trap("tensor data requires contiguous storage");          \
                expected *= dimension;                                                \
            }                                                                         \
        }                                                                             \
        return tensor.storage->data + tensor.storage->offset;                         \
    }                                                                                 \
    FABER_TENSOR_INLINE bool faber_tensor_##NAME##_offset(                            \
        faber_tensor_##NAME tensor, int64_t rank, const int64_t *indices,              \
        size_t *result) {                                                             \
        size_t offset = 0;                                                            \
        int64_t axis;                                                                 \
        if (tensor.storage == NULL || rank < 0 ||                                    \
            (size_t)rank != tensor.storage->rank ||                                   \
            (rank > 0 && indices == NULL)) {                                         \
            return false;                                                             \
        }                                                                             \
        for (axis = 0; axis < rank; axis++) {                                         \
            int64_t dimension = tensor.storage->shape[axis];                         \
            if (indices[axis] < 0 || indices[axis] >= dimension) {                    \
                return false;                                                         \
            }                                                                         \
            offset = offset * (size_t)dimension + (size_t)indices[axis];              \
        }                                                                             \
        *result = offset;                                                             \
        return true;                                                                  \
    }                                                                                 \
    FABER_TENSOR_INLINE ELEM faber_tensor_##NAME##_at(                                \
        faber_tensor_##NAME tensor, int64_t rank, const int64_t *indices) {            \
        size_t offset;                                                                \
        if (!faber_tensor_##NAME##_offset(tensor, rank, indices, &offset) ||          \
            offset >= tensor.storage->data_length) {                                  \
            faber_trap("tensor get invalid index");                               \
        }                                                                             \
        return *faber_tensor_##NAME##_cell(tensor.storage, offset);                   \
    }                                                                                 \
    FABER_TENSOR_INLINE void faber_tensor_##NAME##_set(                              \
        faber_tensor_##NAME tensor, int64_t rank, const int64_t *indices, ELEM value) {\
        size_t offset;                                                                \
        if (!faber_tensor_##NAME##_offset(tensor, rank, indices, &offset) ||          \
            offset >= tensor.storage->data_length) {                                  \
            faber_trap("tensor set invalid index");                                \
        }                                                                             \
        *faber_tensor_##NAME##_cell(tensor.storage, offset) = value;                  \
    }                                                                                 \
    FABER_TENSOR_INLINE ELEM faber_tensor_##NAME##_flat_at(                          \
        faber_tensor_##NAME tensor, int64_t index) {                                 \
        if (tensor.storage == NULL || index < 0 ||                                   \
            (uint64_t)index >= (uint64_t)tensor.storage->data_length) {               \
            faber_trap("tensor get invalid index");                               \
        }                                                                             \
        return *faber_tensor_##NAME##_cell(tensor.storage, (size_t)index);            \
    }                                                                                 \
    FABER_TENSOR_INLINE faber_tensor_##NAME faber_tensor_##NAME##_retain(              \
        faber_tensor_##NAME tensor) {                                                 \
        if (tensor.storage != NULL) {                                                \
            if (tensor.storage->references == SIZE_MAX) {                            \
                faber_trap("tensor reference count overflow");                       \
            }                                                                         \
            tensor.storage->references++;                                            \
        }                                                                             \
        return tensor;                                                                \
    }                                                                                 \
    /* Construct an internal view with absolute element strides and offset. */         \
    FABER_TENSOR_INLINE faber_tensor_##NAME faber_tensor_##NAME##_view_from(          \
        faber_tensor_##NAME source, int64_t rank, const int64_t *shape,               \
        const size_t *strides, size_t offset) {                                        \
        size_t count = faber_tensor_##NAME##_shape_count(rank, shape);                \
        size_t bytes = (size_t)rank * sizeof(size_t);                                 \
        size_t max_offset = offset, axis;                                             \
        faber_tensor_##NAME##_storage *root, *view;                                   \
        faber_tensor_##NAME result;                                                   \
        if (source.storage == NULL || (rank > 0 && strides == NULL) ||                \
            (size_t)rank > SIZE_MAX / sizeof(size_t)) {                               \
            faber_trap("tensor view invalid layout");                                \
        }                                                                             \
        root = source.storage;                                                        \
        while (root->owner != NULL) root = root->owner;                               \
        if (count != 0) {                                                             \
            for (axis = 0; axis < (size_t)rank; axis++) {                             \
                size_t extent = (size_t)shape[axis] - 1;                              \
                if (extent != 0 && strides[axis] > (SIZE_MAX - max_offset) / extent) \
                    faber_trap("tensor view invalid layout");                        \
                max_offset += extent * strides[axis];                                 \
            }                                                                         \
            if (max_offset >= root->data_length) faber_trap("tensor view invalid layout"); \
        } else if (offset > root->data_length) {                                      \
            faber_trap("tensor view invalid layout");                                \
        }                                                                             \
        view = malloc(sizeof *view);                                                  \
        if (view == NULL) faber_trap("out of memory");                              \
        view->shape = rank == 0 ? NULL : malloc((size_t)rank * sizeof(int64_t));      \
        view->strides = bytes == 0 ? NULL : malloc(bytes);                            \
        if (rank != 0 && (view->shape == NULL || view->strides == NULL)) {           \
            free(view->shape); free(view->strides); free(view);                       \
            faber_trap("out of memory");                                             \
        }                                                                             \
        if (rank != 0) {                                                              \
            memcpy(view->shape, shape, (size_t)rank * sizeof(int64_t));              \
            memcpy(view->strides, strides, bytes);                                    \
        }                                                                             \
        faber_tensor_##NAME##_retain(source);                                         \
        view->references = 1; view->rank = (size_t)rank;                              \
        view->length = count; view->data_length = count; view->offset = offset;       \
        view->owner = source.storage; view->data = root->data;                        \
        result.storage = view;                                                        \
        return result;                                                                \
    }                                                                                 \
    /* Reshape shares storage; unchanged shapes preserve even strided layouts. */       \
    FABER_TENSOR_INLINE faber_tensor_##NAME faber_tensor_##NAME##_reshape_view(      \
        faber_tensor_##NAME source, int64_t rank, const int64_t *shape) {             \
        faber_tensor_##NAME##_storage *s = source.storage;                            \
        size_t count, axis, stride = 1;                                               \
        size_t *strides;                                                              \
        bool same;                                                                    \
        faber_tensor_##NAME result;                                                   \
        if (s == NULL) faber_trap("tensor reshape missing storage");                \
        if (rank < 0 || (rank > 0 && shape == NULL))                                 \
            faber_trap("tensor reshape element count mismatch");                    \
        for (axis = 0; axis < (size_t)rank; axis++)                                  \
            if (shape[axis] < 0) faber_trap("tensor reshape element count mismatch"); \
        count = faber_tensor_##NAME##_shape_count(rank, shape);                        \
        if (count != s->length) faber_trap("tensor reshape element count mismatch"); \
        if ((size_t)rank > SIZE_MAX / sizeof(size_t))                                \
            faber_trap("tensor reshape requires a layout-preserving view");          \
        same = (size_t)rank == s->rank;                                               \
        for (axis = 0; same && axis < s->rank; axis++)                               \
            if (shape[axis] != s->shape[axis]) same = false;                          \
        if (!same && s->strides != NULL && s->length != 0) {                         \
            for (axis = s->rank; axis > 0; axis--) {                                 \
                size_t i = axis - 1, dimension = (size_t)s->shape[i];                \
                if ((dimension > 1 && s->strides[i] != stride) ||                   \
                    (dimension != 0 && stride > (size_t)PTRDIFF_MAX / dimension))    \
                    faber_trap("tensor reshape requires a layout-preserving view");  \
                stride *= dimension;                                                  \
            }                                                                         \
        }                                                                             \
        strides = rank == 0 ? NULL : malloc((size_t)rank * sizeof *strides);          \
        if (rank != 0 && strides == NULL) faber_trap("out of memory");              \
        stride = 1;                                                                   \
        for (axis = (size_t)rank; axis > 0; axis--) {                                \
            size_t i = axis - 1, dimension = (size_t)shape[i];                       \
            strides[i] = same && s->strides != NULL ? s->strides[i] : stride;      \
            if ((!same || s->strides == NULL) && dimension != 0 &&                  \
                stride > (size_t)PTRDIFF_MAX / dimension)                            \
                faber_trap("tensor reshape requires a layout-preserving view");      \
            if (!same || s->strides == NULL) stride *= dimension;                    \
        }                                                                             \
        result = faber_tensor_##NAME##_view_from(source, rank, shape, strides,         \
                                                   s->offset);                        \
        free(strides);                                                                \
        return result;                                                                \
    }                                                                                 \
    /* Build a validated axis-zero view; callers validate bounds and positive step. */ \
    FABER_TENSOR_INLINE faber_tensor_##NAME faber_tensor_##NAME##_slice_view(        \
        faber_tensor_##NAME source, size_t start, size_t end, size_t step) {          \
        faber_tensor_##NAME##_storage *s = source.storage;                            \
        int64_t *shape;                                                               \
        size_t *strides, axis, stride = 1, length, offset;                            \
        faber_tensor_##NAME result;                                                   \
        if (s == NULL || s->rank == 0) faber_trap("tensor slice requires rank at least one"); \
        if (step == 0) faber_trap("tensor slice step must be positive");            \
        if (start > end || end > (size_t)s->shape[0])                                \
            faber_trap("tensor slice invalid bounds");                               \
        if (s->rank > SIZE_MAX / sizeof(size_t) ||                                   \
            s->rank > SIZE_MAX / sizeof(int64_t)) faber_trap("tensor slice shape overflow"); \
        shape = malloc(s->rank * sizeof *shape);                                       \
        strides = malloc(s->rank * sizeof *strides);                                 \
        if (shape == NULL || strides == NULL) {                                      \
            free(shape); free(strides); faber_trap("out of memory");                 \
        }                                                                             \
        memcpy(shape, s->shape, s->rank * sizeof *shape);                             \
        for (axis = s->rank; axis > 0; axis--) {                                     \
            size_t i = axis - 1, dimension = (size_t)s->shape[i];                    \
            strides[i] = s->strides == NULL ? stride : s->strides[i];                \
            if (s->strides == NULL) {                                                 \
                if (dimension != 0 && stride > (size_t)PTRDIFF_MAX / dimension)      \
                    faber_trap("tensor slice stride overflow");                     \
                stride *= dimension;                                                  \
            }                                                                         \
        }                                                                             \
        if (start != end && end - start > SIZE_MAX - (step - 1))                    \
            faber_trap("tensor slice shape overflow");                              \
        length = (end - start) / step + ((end - start) % step != 0);                 \
        shape[0] = (int64_t)length;                                                   \
        offset = s->offset;                                                           \
        if (length != 0) {                                                            \
            if (start != 0 && strides[0] > ((size_t)PTRDIFF_MAX - offset) / start)  \
                faber_trap("tensor slice offset overflow");                         \
            offset += start * strides[0];                                             \
        }                                                                             \
        if (step > (size_t)PTRDIFF_MAX ||                                            \
            (step != 0 && strides[0] > (size_t)PTRDIFF_MAX / step))                 \
            faber_trap("tensor slice stride overflow");                             \
        strides[0] *= step;                                                          \
        result = faber_tensor_##NAME##_view_from(source, (int64_t)s->rank, shape,     \
                                                   strides, offset);                  \
        free(shape); free(strides);                                                   \
        return result;                                                                \
    }                                                                                 \
    FABER_TENSOR_INLINE void faber_tensor_##NAME##_release(                           \
        faber_tensor_##NAME *tensor) {                                                \
        if (tensor != NULL && tensor->storage != NULL) {                             \
            faber_tensor_##NAME##_storage *storage = tensor->storage;                 \
            tensor->storage = NULL;                                                  \
            while (storage != NULL && --storage->references == 0) {                  \
                faber_tensor_##NAME##_storage *owner = storage->owner;                \
                if (owner == NULL) free(storage->data);                              \
                free(storage->strides);                                               \
                free(storage->shape);                                                 \
                free(storage);                                                       \
                storage = owner;                                                      \
            }                                                                         \
        }                                                                             \
    }

/* Materialize a rank-2 transpose in fresh storage. Only C targets that admit
   tensor transpose request this helper; the input is released only when owned. */
#define FABER_TENSOR_TRANSPOSE(NAME, ELEM)                                            \
    FABER_TENSOR_INLINE faber_tensor_##NAME faber_tensor_##NAME##_transpose(         \
        faber_tensor_##NAME tensor, unsigned release) {                              \
        faber_tensor_##NAME result;                                                   \
        int64_t shape[2];                                                             \
        size_t rows, columns, row, column;                                            \
        if (tensor.storage == NULL) {                                                 \
            faber_trap("tensor transpose missing storage");                          \
        }                                                                             \
        if (tensor.storage->rank != 2) {                                              \
            faber_trap("tensor transpose requires rank two");                        \
        }                                                                             \
        rows = (size_t)tensor.storage->shape[0];                                      \
        columns = (size_t)tensor.storage->shape[1];                                   \
        shape[0] = tensor.storage->shape[1];                                          \
        shape[1] = tensor.storage->shape[0];                                          \
        result = faber_tensor_##NAME##_empty_shape(2, shape);                         \
        for (row = 0; row < rows; row++) {                                            \
            for (column = 0; column < columns; column++) {                            \
                result.storage->data[column * rows + row] =                          \
                    *faber_tensor_##NAME##_cell(tensor.storage, row * columns + column); \
            }                                                                         \
        }                                                                             \
        if ((release & 1u) != 0) {                                                    \
            faber_tensor_##NAME##_release(&tensor);                                   \
        }                                                                             \
        return result;                                                                \
    }

/* Float tensor arithmetic, instantiated per float family after FABER_TENSOR.
 * Every operation returns a fresh tensor; the operands are untouched unless
 * `release` names a temporary the caller will never read again (bit 0 the
 * left operand, bit 1 the right), which the operation then frees. Element
 * math is plain IEEE: no per-element trap, an overflow is infinity. Shapes
 * must match exactly (the sum, difference and Hadamard forms) or be 2-D with
 * a shared inner extent (the matrix product); a mismatch traps. */
#define FABER_TENSOR_RELEASE(NAME, LEFT, RIGHT, RELEASE)                              \
    do {                                                                              \
        if (((RELEASE) & 1u) != 0) {                                                  \
            faber_tensor_##NAME##_release(&(LEFT));                                   \
        }                                                                             \
        if (((RELEASE) & 2u) != 0) {                                                  \
            faber_tensor_##NAME##_release(&(RIGHT));                                  \
        }                                                                             \
    } while (0)

#define FABER_TENSOR_ZIP(NAME, ELEM, OP, EXPR)                                        \
    FABER_TENSOR_INLINE faber_tensor_##NAME faber_tensor_##NAME##_##OP(               \
        faber_tensor_##NAME left, faber_tensor_##NAME right, unsigned release) {      \
        faber_tensor_##NAME result;                                                   \
        size_t at;                                                                    \
        if (left.storage->rank != right.storage->rank ||                              \
            (left.storage->rank != 0 &&                                               \
             memcmp(left.storage->shape, right.storage->shape,                        \
                    left.storage->rank * sizeof(int64_t)) != 0)) {                    \
            faber_trap("tensor operands have different shapes");                      \
        }                                                                             \
        result = faber_tensor_##NAME##_empty_shape(                                   \
            (int64_t)left.storage->rank, left.storage->shape);                        \
        for (at = 0; at < left.storage->length; at++) {                               \
            ELEM a = *faber_tensor_##NAME##_cell(left.storage, at);                   \
            ELEM b = *faber_tensor_##NAME##_cell(right.storage, at);                  \
            result.storage->data[at] = (EXPR);                                        \
        }                                                                             \
        FABER_TENSOR_RELEASE(NAME, left, right, release);                             \
        return result;                                                                \
    }

#define FABER_TENSOR_LIFT(NAME, ELEM, OP, EXPR)                                       \
    FABER_TENSOR_INLINE faber_tensor_##NAME faber_tensor_##NAME##_lift_##OP(          \
        faber_tensor_##NAME tensor, ELEM scalar, unsigned release) {                  \
        faber_tensor_##NAME result = faber_tensor_##NAME##_empty_shape(               \
            (int64_t)tensor.storage->rank, tensor.storage->shape);                    \
        size_t at;                                                                    \
        for (at = 0; at < tensor.storage->length; at++) {                             \
            ELEM a = *faber_tensor_##NAME##_cell(tensor.storage, at);                 \
            ELEM b = scalar;                                                          \
            result.storage->data[at] = (EXPR);                                        \
        }                                                                             \
        if ((release & 1u) != 0) {                                                    \
            faber_tensor_##NAME##_release(&tensor);                                   \
        }                                                                             \
        return result;                                                                \
    }

#define FABER_TENSOR_MATH(NAME, ELEM, OP, EXPR)                                      \
    FABER_TENSOR_INLINE faber_tensor_##NAME faber_tensor_##NAME##_math_##OP(         \
        faber_tensor_##NAME tensor, unsigned release) {                              \
        faber_tensor_##NAME result = faber_tensor_##NAME##_empty_shape(              \
            (int64_t)tensor.storage->rank, tensor.storage->shape);                   \
        size_t at;                                                                   \
        for (at = 0; at < tensor.storage->length; at++) {                            \
            ELEM a = *faber_tensor_##NAME##_cell(tensor.storage, at);                 \
            result.storage->data[at] = (EXPR);                                       \
        }                                                                            \
        if ((release & 1u) != 0) {                                                   \
            faber_tensor_##NAME##_release(&tensor);                                  \
        }                                                                            \
        return result;                                                               \
    }

#define FABER_TENSOR_ABS_INT(IN, OUT, ELEM, EXPR)                                    \
    FABER_TENSOR_INLINE faber_tensor_##OUT faber_tensor_##IN##_math_abs_int(         \
        faber_tensor_##IN tensor, unsigned release) {                                \
        faber_tensor_##OUT result = faber_tensor_##OUT##_empty_shape(                \
            (int64_t)tensor.storage->rank, tensor.storage->shape);                   \
        size_t at;                                                                   \
        for (at = 0; at < tensor.storage->length; at++) {                            \
            ELEM a = *faber_tensor_##IN##_cell(tensor.storage, at);                   \
            result.storage->data[at] = (EXPR);                                       \
        }                                                                            \
        if ((release & 1u) != 0) {                                                   \
            faber_tensor_##IN##_release(&tensor);                                    \
        }                                                                            \
        return result;                                                               \
    }

#define FABER_TENSOR_ARITH(NAME, ELEM)                                                \
    FABER_TENSOR_ZIP(NAME, ELEM, add, a + b)                                          \
    FABER_TENSOR_ZIP(NAME, ELEM, sub, a - b)                                          \
    FABER_TENSOR_ZIP(NAME, ELEM, mul, a * b)                                          \
    FABER_TENSOR_ZIP(NAME, ELEM, div, a / b)                                          \
    FABER_TENSOR_LIFT(NAME, ELEM, add, a + b)                                         \
    FABER_TENSOR_LIFT(NAME, ELEM, sub, a - b)                                         \
    FABER_TENSOR_LIFT(NAME, ELEM, rsub, b - a)                                        \
    FABER_TENSOR_LIFT(NAME, ELEM, mul, a * b)                                         \
    FABER_TENSOR_LIFT(NAME, ELEM, div, a / b)                                         \
    FABER_TENSOR_LIFT(NAME, ELEM, rdiv, b / a)                                        \
    /* Bounded output-column tiles; dots accumulate in \
     * f64 and round once to ELEM. */ \
    FABER_TENSOR_INLINE faber_tensor_##NAME faber_tensor_##NAME##_matmul( \
        faber_tensor_##NAME left, faber_tensor_##NAME right, unsigned release) { \
        faber_tensor_##NAME result; \
        int64_t shape[2]; \
        size_t rows, inner, columns, i, j, k, start, width; \
        if (left.storage->rank != 2 || right.storage->rank != 2 || \
            left.storage->shape[1] != right.storage->shape[0]) { \
            faber_trap("tensor matrix product shapes do not agree"); \
        } \
        rows = (size_t)left.storage->shape[0]; \
        inner = (size_t)left.storage->shape[1]; \
        columns = (size_t)right.storage->shape[1]; \
        shape[0] = left.storage->shape[0]; \
        shape[1] = right.storage->shape[1]; \
        result = faber_tensor_##NAME##_empty_shape(2, shape); \
        for (i = 0; i < rows; i++) { \
            ELEM *out = result.storage->data + i * columns; \
            for (start = 0; start < columns;) { \
                double accum[32] = {0.0}; \
                width = columns - start; \
                if (width > 32) { \
                    width = 32; \
                } \
                for (k = 0; k < inner; k++) { \
                    ELEM a = *faber_tensor_##NAME##_cell(left.storage, i * inner + k); \
                    for (j = 0; j < width; j++) { \
                        ELEM b = *faber_tensor_##NAME##_cell( \
                            right.storage, k * columns + start + j); \
                        accum[j] += (double)a * (double)b; \
                    } \
                } \
                for (j = 0; j < width; j++) { \
                    out[start + j] = (ELEM)accum[j]; \
                } \
                start += width; \
            } \
        } \
        FABER_TENSOR_RELEASE(NAME, left, right, release); \
        return result; \
    }

/* The exact whole-tensor float sum: every binary32/binary64 element widens into the exact
   binary64 accumulator and rounds once, as faber_list_f32_sum does. The destination store
   applies the declared float width. */
#define FABER_TENSOR_SUM(NAME)                                                        \
    FABER_TENSOR_INLINE double faber_tensor_##NAME##_sum(                             \
        faber_tensor_##NAME tensor, unsigned release) {                               \
        faber_f64_sum sum = {0};                                                      \
        size_t at;                                                                    \
        for (at = 0; at < tensor.storage->length; at++) {                             \
            faber_f64_sum_add(&sum, (double)*faber_tensor_##NAME##_cell(tensor.storage, at)); \
        }                                                                             \
        if ((release & 1u) != 0) {                                                    \
            faber_tensor_##NAME##_release(&tensor);                                   \
        }                                                                             \
        return faber_f64_sum_total(&sum);                                             \
    }

/* The checked exact whole-tensor integer sum in the shared exact window, as the
   list sums do: each element widens exactly, each addition is range-checked, and
   the destination store applies the declared integer width. */
#define FABER_TENSOR_EXACT_SUM(NAME)                                                  \
    FABER_TENSOR_INLINE faber_i128 faber_tensor_##NAME##_exact_sum(                   \
        faber_tensor_##NAME tensor, unsigned release) {                               \
        faber_i128 total = 0;                                                         \
        size_t at;                                                                    \
        for (at = 0; at < tensor.storage->length; at++) {                             \
            total = faber_add(total, (faber_i128)*faber_tensor_##NAME##_cell(tensor.storage, at)); \
        }                                                                             \
        if ((release & 1u) != 0) {                                                    \
            faber_tensor_##NAME##_release(&tensor);                                   \
        }                                                                             \
        return total;                                                                 \
    }

/* The whole-tensor mean in binary64: cells accumulate in order and divide by the
   logical count, so an empty tensor yields NaN, as the runner does. */
#define FABER_TENSOR_MEDIA(NAME)                                                      \
    FABER_TENSOR_INLINE double faber_tensor_##NAME##_media(                           \
        faber_tensor_##NAME tensor, unsigned release) {                               \
        double sum = 0.0;                                                             \
        size_t length = tensor.storage->length;                                       \
        size_t at;                                                                    \
        for (at = 0; at < length; at++) {                                             \
            sum += (double)*faber_tensor_##NAME##_cell(tensor.storage, at);           \
        }                                                                             \
        if ((release & 1u) != 0) {                                                    \
            faber_tensor_##NAME##_release(&tensor);                                   \
        }                                                                             \
        return sum / (double)length;                                                  \
    }

/* Whole-tensor extrema fold in binary64 like the runner's NaN-skipping max/min:
   a NaN cell never wins against a numeric cell and an all-NaN fold stays NaN.
   The opt form carries the runner's nil for an empty tensor as none; the plain
   form upholds the non-empty scalar result contract and traps on empty. */
#define FABER_TENSOR_EXTREMUM(NAME, DIRECTION, OP)                                    \
    FABER_TENSOR_INLINE faber_opt_f64 faber_tensor_##NAME##_##DIRECTION##_opt(        \
        faber_tensor_##NAME tensor, unsigned release) {                               \
        faber_opt_f64 result = {0};                                                   \
        size_t at;                                                                    \
        if (tensor.storage->length != 0) {                                            \
            result.has = true;                                                        \
            result.value = (double)*faber_tensor_##NAME##_cell(tensor.storage, 0);    \
            for (at = 1; at < tensor.storage->length; at++) {                         \
                result.value = OP(result.value, (double)*faber_tensor_##NAME##_cell(tensor.storage, at)); \
            }                                                                         \
        }                                                                             \
        if ((release & 1u) != 0) {                                                    \
            faber_tensor_##NAME##_release(&tensor);                                   \
        }                                                                             \
        return result;                                                                \
    }                                                                                 \
    FABER_TENSOR_INLINE double faber_tensor_##NAME##_##DIRECTION(                     \
        faber_tensor_##NAME tensor, unsigned release) {                               \
        faber_opt_f64 result =                                                        \
            faber_tensor_##NAME##_##DIRECTION##_opt(tensor, release);                 \
        if (!result.has) {                                                            \
            faber_trap("tensor " #DIRECTION " of an empty tensor");                 \
        }                                                                             \
        return result.value;                                                          \
    }

/* Exact integer extrema retain the source cell's ordering, including uint64_t. */
#define FABER_TENSOR_INTEGER_EXTREMUM(NAME, CELL, DIRECTION, CMP, OPT)                 \
    FABER_TENSOR_INLINE OPT faber_tensor_##NAME##_##DIRECTION##_opt(                  \
        faber_tensor_##NAME tensor, unsigned release) {                              \
        OPT result = {0};                                                            \
        if (tensor.storage->length != 0) {                                           \
            CELL best = *faber_tensor_##NAME##_cell(tensor.storage, 0);               \
            result.has = true;                                                       \
            for (size_t at = 1; at < tensor.storage->length; at++) {                  \
                CELL value = *faber_tensor_##NAME##_cell(tensor.storage, at);         \
                if (value CMP best) best = value;                                    \
            }                                                                        \
            result.value = best;                                                     \
        }                                                                            \
        if ((release & 1u) != 0) faber_tensor_##NAME##_release(&tensor);             \
        return result;                                                               \
    }                                                                                \
    FABER_TENSOR_INLINE CELL faber_tensor_##NAME##_##DIRECTION(                       \
        faber_tensor_##NAME tensor, unsigned release) {                              \
        OPT result = faber_tensor_##NAME##_##DIRECTION##_opt(tensor, release);        \
        if (!result.has) faber_trap("tensor " #DIRECTION " of an empty tensor");      \
        return (CELL)result.value;                                                   \
    }

/* The Euclidean norm: squares accumulate in binary64 over the logical cells and
   the square root rounds once; the destination store casts to the element carrier. */
#define FABER_TENSOR_NORM(NAME)                                                       \
    FABER_TENSOR_INLINE double faber_tensor_##NAME##_norm(                            \
        faber_tensor_##NAME tensor, unsigned release) {                               \
        double sum = 0.0;                                                             \
        size_t at;                                                                    \
        for (at = 0; at < tensor.storage->length; at++) {                             \
            double cell = (double)*faber_tensor_##NAME##_cell(tensor.storage, at);    \
            sum += cell * cell;                                                       \
        }                                                                             \
        if ((release & 1u) != 0) {                                                    \
            faber_tensor_##NAME##_release(&tensor);                                   \
        }                                                                             \
        return sqrt(sum);                                                             \
    }

/* Copy every element of src into dst's existing storage, keeping dst's identity.
   Opt-in: only targets that admit the copy-into statement request it. */
#define FABER_TENSOR_COPY(NAME, ELEM)                                                 \
    FABER_TENSOR_INLINE void faber_tensor_##NAME##_copy_into(                         \
        faber_tensor_##NAME dst, faber_tensor_##NAME src, unsigned release) {         \
        if (dst.storage == NULL || src.storage == NULL) {                             \
            faber_trap("tensor copy into missing storage");                           \
        }                                                                             \
        if (dst.storage->rank != src.storage->rank ||                                 \
            (dst.storage->rank != 0 &&                                                \
                memcmp(dst.storage->shape, src.storage->shape,                        \
                    dst.storage->rank * sizeof(int64_t)) != 0)) {                     \
            faber_trap("tensor copy into shape mismatch");                            \
        }                                                                             \
        {                                                                             \
            size_t index, count = dst.storage->length;                                 \
            ELEM *snapshot;                                                           \
            if (count > SIZE_MAX / sizeof(ELEM)) faber_trap("tensor element count overflow"); \
            snapshot = count == 0 ? NULL : malloc(count * sizeof(ELEM));              \
            if (count != 0 && snapshot == NULL) faber_trap("out of memory");          \
            for (index = 0; index < count; index++)                                  \
                snapshot[index] = *faber_tensor_##NAME##_cell(src.storage, index);    \
            for (index = 0; index < count; index++)                                  \
                *faber_tensor_##NAME##_cell(dst.storage, index) = snapshot[index];    \
            free(snapshot);                                                           \
        }                                                                             \
        if ((release & 1u) != 0) {                                                    \
            faber_tensor_##NAME##_release(&src);                                      \
        }                                                                             \
    }
