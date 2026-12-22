# Generated tensor carrier for Python modules that declare or use a tensor.
# Trap values are supplied by the emitter from radix-runtime-contract.

import math as _faber_tensor_math
import struct as _faber_tensor_struct
import sys as _faber_tensor_sys

def _faber_indices(index):
    return list(index) if isinstance(index, (tuple, list)) else [index]

def _faber_tensor_f32(value):
    try:
        return _faber_tensor_struct.unpack("f", _faber_tensor_struct.pack("f", value))[0]
    except OverflowError:
        return float("inf") if value > 0 else float("-inf")

def _faber_div(a, b, kind="integer"):
    if b == 0:
        raise FaberTrap(f"{kind} division failed", {trap_class})
    return a // b

def _faber_mod(a, b, kind="integer"):
    if b == 0:
        raise FaberTrap(f"{kind} division failed", {trap_class})
    return a % b

def _faber_tdiv(a, b, narrow=False):
    if b == 0:
        raise FaberTrap("integer division failed", {trap_class})
    quotient = float(a) / float(b)
    return _faber_tensor_f32(quotient) if narrow else quotient

def _faber_fdiv(a, b):
    try:
        return a / b
    except ZeroDivisionError:
        if a != a or a == 0:
            return float("nan")
        import math
        negative = (a < 0) != (math.copysign(1.0, b) < 0)
        return float("-inf") if negative else float("inf")

def _faber_fmod(a, b):
    if b == 0:
        return float("nan")
    return a % b

def _faber_bit_mask(value, mask):
    return int(value) & mask


class _FaberTensorPolicy:
    """Picklable store policy wrapper for `_FaberTensor`."""

    def __init__(self, fn, *args):
        self.fn = fn
        self.args = args

    def __call__(self, value):
        return self.fn(value, *self.args)


class _FaberTensor:
    """Flat row-major tensor storage carried by a shared Python object handle."""

    def __init__(self, data, shape, store_policy=None):
        self.data = list(data)
        self.shape = list(shape)
        self._store_policy = store_policy if store_policy is not None else self._identity_store
        self.edgeShift = None
        self.edgePolicy = None

    @staticmethod
    def _identity_store(value):
        return value

    @staticmethod
    def _error(name):
        return _FABER_TENSOR_ERRORS[name]

    @staticmethod
    def _element_count(shape, negative_error=None):
        count = 1
        for dim in shape:
            if dim < 0:
                error = negative_error or _FaberTensor._error("negative_dim")
                raise FaberTrap(error, {trap_class})
            count *= dim
            if count > _faber_tensor_sys.maxsize:
                raise FaberTrap(_FaberTensor._error("element_count_overflow"), {trap_class})
        return count

    @staticmethod
    def _offset(shape, indices, negative_error):
        if any(index < 0 for index in indices):
            raise FaberTrap(_FaberTensor._error(negative_error), {trap_class})
        if len(indices) != len(shape):
            return None
        offset = 0
        stride = 1
        for axis in range(len(shape) - 1, -1, -1):
            index = indices[axis]
            dim = shape[axis]
            if index >= dim:
                return None
            offset += index * stride
            stride *= dim
        return offset

    @staticmethod
    def _checked_offset(shape, indices):
        if len(indices) != len(shape):
            return None
        offset = 0
        stride = 1
        for axis in range(len(shape) - 1, -1, -1):
            index = indices[axis]
            dim = shape[axis]
            if not index >= 0 or index >= dim:
                return None
            offset += index * stride
            stride *= dim
        return offset

    @staticmethod
    def _indices(indices):
        return indices if isinstance(indices, (list, tuple)) else [indices]

    @staticmethod
    def from_flat(data, shape, store_policy=None):
        count = _FaberTensor._element_count(shape)
        if count != len(data):
            raise FaberTrap(
                _FaberTensor._error("conversion_count_mismatch").format(
                    expected=count, actual=len(data)
                ), {trap_class})
        policy = store_policy if store_policy is not None else _FaberTensor._identity_store
        return _FaberTensor([policy(value) for value in data], shape, policy)

    @staticmethod
    def from_array(source, shape, store_policy=None, fallback=None):
        data = []
        _FaberTensor._flatten(source, data)
        count = _FaberTensor._element_count(shape)
        if count != len(data):
            if fallback is not None:
                return fallback() if callable(fallback) else fallback
            raise FaberError(
                _FaberTensor._error("conversion_count_mismatch").format(
                    expected=count, actual=len(data)
                )
            )
        policy = store_policy if store_policy is not None else _FaberTensor._identity_store
        return _FaberTensor([policy(value) for value in data], shape, policy)

    @staticmethod
    def _flatten(source, out):
        if isinstance(source, (list, tuple)):
            for value in source:
                _FaberTensor._flatten(value, out)
        else:
            out.append(source)

    @staticmethod
    def fromArray(source, shape, convert=None, fallback=None, failureText=None):
        data = []
        _FaberTensor._flatten(source, data)
        converter = convert if convert is not None else (lambda value: value)
        data = [converter(value) for value in data]
        if _FaberTensor._element_count(shape) != len(data):
            if fallback is not None:
                return fallback
            expected = _FaberTensor._element_count(shape)
            raise FaberTrap(
                _FaberTensor._error("conversion_count_mismatch").format(
                    expected=expected, actual=len(data)
                ), {trap_class})
        return _FaberTensor(data, shape)

    @staticmethod
    def fromBounded(source, shape, convert, fill, fallback=None, store_policy=None):
        data = []
        _FaberTensor._flatten(source, data)
        count = _FaberTensor._element_count(shape)
        if len(data) > count:
            if fallback is not None:
                return fallback
            raise FaberTrap(_FaberTensor._error("bounded_conversion"), {trap_class})
        values = [fill for _ in range(count)]
        for index, value in enumerate(data):
            values[index] = convert(value)
        return _FaberTensor.from_flat(values, shape, store_policy)

    @staticmethod
    def fromBytes(bytes_, shape, getter, little, fallback=None):
        formats = {
            "getInt8": "b", "getUint8": "B", "getInt16": "h", "getUint16": "H",
            "getInt32": "i", "getUint32": "I", "getInt64": "q", "getUint64": "Q",
            "getFloat32": "f", "getFloat64": "d",
        }
        fmt = formats[getter]
        size = _faber_tensor_struct.calcsize(fmt)
        count = _FaberTensor._element_count(shape)
        if len(bytes_) != count * size:
            if fallback is not None:
                return fallback
            raise FaberError(_FaberTensor._error("bytes_tensor_length"))
        prefix = "<" if little else ">"
        packed = bytes(byte & 255 for byte in bytes_)
        data = [
            _faber_tensor_struct.unpack_from(prefix + fmt, packed, index * size)[0]
            for index in range(count)
        ]
        return _FaberTensor(data, shape)

    @staticmethod
    def empty(shape=None, store_policy=None):
        return _FaberTensor([], [] if shape is None else shape, store_policy)

    def crea(self, fill, shape):
        count = self._element_count(shape, self._error("crea_shape"))
        return _FaberTensor([self._store_policy(fill) for _ in range(count)], shape, self._store_policy)

    def strue(self, data, shape):
        if self._element_count(shape) != len(data):
            raise FaberTrap(self._error("forma_element_count"), {trap_class})
        return _FaberTensor(data, shape, self._store_policy)

    def longitudo(self):
        return self._element_count(self.shape)

    def __len__(self):
        return self.longitudo()

    def rank(self):
        return len(self.shape)

    def norm(self):
        return _faber_tensor_math.sqrt(sum(float(value) ** 2 for value in self.data))

    def shape_list(self):
        return self.shape.copy()

    def reshape(self, shape):
        if self._element_count(shape, self._error("forma_reshape")) != len(self.data):
            raise FaberTrap(self._error("forma_reshape"), {trap_class})
        return _FaberTensor(self.data, shape, self._store_policy)

    def expande(self, shape):
        count = self._element_count(shape)
        source_rank = len(self.shape)
        target_rank = len(shape)
        impossible = float("inf")

        def stretch_cost(source_axis, target_axis):
            if self.shape[source_axis] == shape[target_axis]:
                return 0
            if self.shape[source_axis] == 1:
                return 1
            return impossible

        costs = [[0 if axis == source_rank else impossible for _ in range(target_rank + 1)]
                 for axis in range(source_rank + 1)]
        for source_axis in range(source_rank - 1, -1, -1):
            for target_axis in range(target_rank - 1, -1, -1):
                costs[source_axis][target_axis] = min(
                    costs[source_axis][target_axis + 1],
                    stretch_cost(source_axis, target_axis)
                    + costs[source_axis + 1][target_axis + 1],
                )
        if costs[0][0] == impossible:
            raise FaberTrap(self._error("broadcast_shape"), {trap_class})

        target_to_source = [-1] * target_rank
        source_axis = 0
        target_axis = 0
        while source_axis < source_rank:
            skip_target = costs[source_axis][target_axis + 1]
            map_target = (
                stretch_cost(source_axis, target_axis)
                + costs[source_axis + 1][target_axis + 1]
            )
            if skip_target <= map_target:
                target_axis += 1
            else:
                target_to_source[target_axis] = source_axis
                source_axis += 1
                target_axis += 1

        source_strides = [0] * source_rank
        stride = 1
        for axis in range(source_rank - 1, -1, -1):
            source_strides[axis] = stride
            stride *= self.shape[axis]
        strides = [
            source_strides[source] if source >= 0 and self.shape[source] == shape[axis] else 0
            for axis, source in enumerate(target_to_source)
        ]
        counters = [0] * target_rank
        position = 0
        data = []
        for _ in range(count):
            data.append(self.data[position])
            for axis in range(target_rank - 1, -1, -1):
                counters[axis] += 1
                if counters[axis] < shape[axis]:
                    position += strides[axis]
                    break
                counters[axis] = 0
                position -= strides[axis] * (shape[axis] - 1)
        return _FaberTensor(data, shape, self._store_policy)

    def accipe(self, indices):
        offset = self._checked_offset(self.shape, self._indices(indices))
        if offset is None:
            raise FaberTrap(self._error("accipe"), {trap_class})
        return self.data[offset]

    def get(self, indices):
        offset = self._checked_offset(self.shape, self._indices(indices))
        if offset is None:
            raise FaberError(self._error("accipe"))
        return self.data[offset]

    def set(self, indices, value):
        # Method form: an out-of-range store reports on the error channel.
        offset = self._checked_offset(self.shape, self._indices(indices))
        if offset is None:
            raise FaberError(self._error("ponde"))
        self.data[offset] = self._store_policy(value)

    def __getitem__(self, indices):
        offset = self._offset(self.shape, self._indices(indices), "accipe")
        if offset is None:
            raise FaberTrap(self._error("accipe"), {trap_class})
        return self.data[offset]

    def __setitem__(self, indices, value):
        self.ponde(indices, value)

    def accipeChecked(self, indices):
        offset = self._checked_offset(self.shape, self._indices(indices))
        if offset is None:
            return {"ok": False, "error": self._error("accipe")}
        return {"ok": True, "value": self.data[offset]}

    def pondeChecked(self, indices, value):
        offset = self._checked_offset(self.shape, self._indices(indices))
        if offset is None:
            return {"ok": False, "error": self._error("ponde")}
        self.data[offset] = self._store_policy(value)
        return {"ok": True, "value": None}

    def ponde(self, indices, value):
        offset = self._offset(self.shape, self._indices(indices), "ponde")
        if offset is None:
            raise FaberTrap(self._error("ponde"), {trap_class})
        self.data[offset] = self._store_policy(value)

    def writeValues(self, source):
        if self.edgeShift is not None:
            raise FaberTrap(self._error("edge_read_only"), {trap_class})
        if self.shape != source.shape:
            raise FaberTrap(self._error("copy_into"), {trap_class})
        if source.edgeShift is not None:
            source = source.materialize()
        for index in range(len(self.data)):
            self.data[index] = self._store_policy(source.data[index])

    def reple(self, value):
        if self.edgeShift is not None:
            raise FaberTrap(self._error("edge_read_only"), {trap_class})
        for index in range(len(self.data)):
            self.data[index] = self._store_policy(value)

    def reple_bound(self, value):
        return self.crea(value, list(self.shape))

    def flatten(self):
        if self.edgeShift is not None:
            return self.materialize().data.copy()
        return self.data.copy()

    def __repr__(self):
        return repr(self.flatten())

    def sectio(self, start, end):
        if start < 0 or end < 0 or end < start:
            raise FaberTrap(self._error("sectio"), {trap_class})
        inner = self._element_count(self.shape[1:])
        shape = [end - start, *self.shape[1:]]
        return _FaberTensor(
            self.data[start * inner:end * inner], shape, self._store_policy
        )

    def disloco(self, offsets):
        if self.edgeShift is not None:
            raise FaberTrap(self._error("edge_not_shifted"), {trap_class})
        if len(offsets) != len(self.shape):
            raise FaberTrap(self._error("edge_rank"), {trap_class})
        view = _FaberTensor(self.data, self.shape, self._store_policy)
        view.edgeShift = list(offsets)
        return view

    def limes(self, policy):
        if self.edgeShift is None or self.edgePolicy is not None:
            raise FaberTrap(self._error("edge_not_shifted"), {trap_class})
        view = _FaberTensor(self.data, self.shape, self._store_policy)
        view.edgeShift = self.edgeShift.copy()
        view.edgePolicy = policy
        return view

    def materialize(self):
        if self.edgeShift is None:
            return _FaberTensor(self.data, self.shape, self._store_policy)
        if self.edgePolicy is None:
            raise FaberTrap(self._error("materialize_unresolved"), {trap_class})
        count = self._element_count(self.shape)
        counters = [0] * len(self.shape)
        data = []
        for _ in range(count):
            data.append(self._edge_read(counters.copy(), self.edgeShift, self.edgePolicy))
            for axis in range(len(self.shape) - 1, -1, -1):
                counters[axis] += 1
                if counters[axis] < self.shape[axis]:
                    break
                counters[axis] = 0
        return _FaberTensor(data, self.shape, self._store_policy)

    def _edge_read(self, coordinate, shift, policy):
        shifted = [value + shift[axis] for axis, value in enumerate(coordinate)]
        if isinstance(policy, dict) and "kind" in policy:
            mapped = [
                self._map_edge_axis(policy["kind"], value, self.shape[axis])
                for axis, value in enumerate(shifted)
            ]
            offset = self._offset(self.shape, mapped, "accipe")
            if offset is None:
                raise FaberTrap(self._error("edge_policy"), {trap_class})
            return self.data[offset]
        direct = self._checked_offset(self.shape, shifted)
        if policy is None:
            return self.data[direct] if direct is not None else None
        if direct is not None:
            return self.data[direct]
        try:
            remapped = policy["remap"](shifted)
            offset = self._checked_offset(self.shape, remapped)
            if offset is None:
                raise FaberTrap(self._error("edge_policy"), {trap_class})
            transform = policy.get("transform")
            return self.data[offset] if transform is None else transform(shifted, self.data[offset])
        except (KeyError, TypeError, ValueError):
            raise FaberTrap(self._error("edge_policy"), {trap_class}) from None

    @staticmethod
    def _map_edge_axis(policy, coordinate, extent):
        if extent <= 0:
            raise FaberTrap(_FaberTensor._error("edge_policy"), {trap_class})
        if extent == 1:
            return 0
        if policy == "clamp":
            return min(max(coordinate, 0), extent - 1)
        if policy == "wrap":
            return ((coordinate % extent) + extent) % extent
        if policy == "reflect":
            period = 2 * (extent - 1)
            folded = ((coordinate % period) + period) % period
            return folded if folded < extent else period - folded
        raise FaberTrap(_FaberTensor._error("edge_policy"), {trap_class})

    def __iter__(self):
        return iter(self.data)

    def _coordinate_items(self):
        for flat_index, value in enumerate(self.data):
            remaining = flat_index
            coordinates = [0] * len(self.shape)
            for axis in range(len(self.shape) - 1, -1, -1):
                extent = self.shape[axis]
                coordinates[axis] = remaining % extent
                remaining //= extent
            yield tuple(coordinates), value

    @staticmethod
    def _broadcast_shape(left, right):
        rank = max(len(left), len(right))
        result = [1] * rank
        for axis in range(rank):
            ldim = left[axis - rank] if axis >= rank - len(left) else 1
            rdim = right[axis - rank] if axis >= rank - len(right) else 1
            if ldim != rdim and ldim != 1 and rdim != 1:
                raise FaberTrap(_FaberTensor._error("broadcast_shape"), {trap_class})
            result[axis] = max(ldim, rdim)
        return result

    @staticmethod
    def _broadcast_coordinate(position, result_shape, source_shape):
        if not source_shape:
            return []
        coordinates = [0] * len(result_shape)
        for axis in range(len(result_shape) - 1, -1, -1):
            extent = result_shape[axis]
            coordinates[axis] = position % extent if extent else 0
            position = position // extent if extent else 0
        shift = len(result_shape) - len(source_shape)
        return [
            0 if source_shape[axis] == 1 else coordinates[axis + shift]
            for axis in range(len(source_shape))
        ]

    @staticmethod
    def _broadcast_offset(position, result_shape, source_shape):
        coordinates = _FaberTensor._broadcast_coordinate(
            position, result_shape, source_shape
        )
        offset = 0
        stride = 1
        for axis in range(len(source_shape) - 1, -1, -1):
            offset += coordinates[axis] * stride
            stride *= source_shape[axis]
        return offset

    def _broadcast_value(self, index, result_shape):
        """Read one broadcast element, resolving an edge view at its own coordinate."""
        if self.edgeShift is None:
            offset = _FaberTensor._broadcast_offset(index, result_shape, self.shape)
            return self.data[offset]
        return self._edge_read(
            _FaberTensor._broadcast_coordinate(index, result_shape, self.shape),
            self.edgeShift,
            self.edgePolicy,
        )

    def _binary_values(self, other, operation, preserve_store=True):
        store_policy = self._store_policy if preserve_store else None
        if isinstance(other, _FaberTensor):
            shape = self._broadcast_shape(self.shape, other.shape)
            count = self._element_count(shape)
            values = [
                operation(
                    self._broadcast_value(index, shape),
                    other._broadcast_value(index, shape),
                )
                for index in range(count)
            ]
            return _FaberTensor(values, shape, store_policy)
        return _FaberTensor(
            [operation(left, other) for left in self.data],
            self.shape,
            store_policy,
        )

    def __truediv__(self, other):
        def divide(left, right):
            if type(left) is int and type(right) is int:
                return left // right
            return left / right
        return self._binary_values(other, divide)

    def __rtruediv__(self, other):
        return self._binary_values_left(other, lambda left, right: left // right
                                        if type(left) is int and type(right) is int
                                        else left / right)

    def __mod__(self, other):
        return self._binary_values(other, lambda left, right: left % right)

    def __rmod__(self, other):
        return self._binary_values_left(other, lambda left, right: left % right)

    def _binary_values_left(self, left, operation):
        return _FaberTensor(
            [operation(left, value) for value in self.data],
            self.shape,
            self._store_policy,
        )

    def __add__(self, other):
        return self.addita(other)

    def __radd__(self, other):
        return self._binary_values_left(other, lambda left, right: left + right)

    def __sub__(self, other):
        return self._binary_values(other, lambda left, right: left - right)

    def __rsub__(self, other):
        return self._binary_values_left(other, lambda left, right: left - right)

    def __mul__(self, other):
        return self.multiplicata(other)

    def __rmul__(self, other):
        return self._binary_values_left(other, lambda left, right: left * right)

    def __eq__(self, other):
        return self._binary_values(other, lambda left, right: left == right, False)

    def __ne__(self, other):
        return self._binary_values(other, lambda left, right: left != right, False)

    __hash__ = None

    @staticmethod
    def lift(left, right, operation, store_policy=None):
        if isinstance(left, _FaberTensor) and isinstance(right, _FaberTensor):
            shape = _FaberTensor._broadcast_shape(left.shape, right.shape)
            count = _FaberTensor._element_count(shape)
            values = [
                operation(
                    left._broadcast_value(index, shape),
                    right._broadcast_value(index, shape),
                )
                for index in range(count)
            ]
        elif isinstance(left, _FaberTensor):
            shape = left.shape
            if left.edgeShift is None:
                values = [operation(value, right) for value in left.data]
            else:
                values = [
                    operation(
                        left._edge_read(list(coordinate), left.edgeShift, left.edgePolicy),
                        right,
                    )
                    for coordinate in __import__("itertools").product(
                        *(range(dim) for dim in shape)
                    )
                ]
        elif isinstance(right, _FaberTensor):
            shape = right.shape
            if right.edgeShift is None:
                values = [operation(left, value) for value in right.data]
            else:
                values = [
                    operation(
                        left,
                        right._edge_read(list(coordinate), right.edgeShift, right.edgePolicy),
                    )
                    for coordinate in __import__("itertools").product(
                        *(range(dim) for dim in shape)
                    )
                ]
        else:
            raise TypeError
        return _FaberTensor.from_flat(values, shape, store_policy)

    @staticmethod
    def map(source, operation, store_policy=None):
        return _FaberTensor.from_flat(
            [operation(value) for value in source.data], source.shape, store_policy
        )

    @staticmethod
    def select(mask, when_true, when_false, store_policy=None):
        paired = _FaberTensor.lift(mask, when_true, lambda flag, value: (flag, value))
        return _FaberTensor.lift(
            paired,
            when_false,
            lambda pair, other: pair[1] if pair[0] else other,
            store_policy,
        )

    def addita(self, other):
        return self._binary_values(other, lambda left, right: left + right)

    def subtracta(self, other):
        return self._binary_values(other, lambda left, right: left - right)

    def multiplicata(self, other):
        return self._binary_values(other, lambda left, right: left * right)

    def maximus(self, bound):
        return self.lift(self, bound, lambda value, other: max(value, other))

    def minimus(self, bound):
        return self.lift(self, bound, lambda value, other: min(value, other))

    def summa(self):
        return sum(self.data)

    def mean(self):
        return sum(self.data) / len(self.data) if self.data else float("nan")

    def maxima(self):
        return max(self.data) if self.data else None

    def minima(self):
        return min(self.data) if self.data else None

    def matmul(self, other, single=False):
        if len(self.shape) < 2:
            raise FaberTrap(self._error("matmul_receiver_rank"), {trap_class})
        vector = len(other.shape) == 1
        if len(other.shape) != 2 and not vector:
            raise FaberTrap(self._error("matmul_argument_rank"), {trap_class})
        rank = len(self.shape)
        leading = self.shape[:rank - 2]
        inner = self.shape[-1]
        rows = self._element_count(self.shape) // inner if inner else 0
        other_inner, columns = (other.shape[0], 1) if vector else other.shape
        if inner != other_inner:
            raise FaberTrap(self._error("matmul_inner_dimension"), {trap_class})
        data = [0] * (rows * columns)
        for row in range(rows):
            left_base = row * inner
            out_base = row * columns
            for k in range(inner):
                left = self.data[left_base + k]
                right_base = k * columns
                for column in range(columns):
                    data[out_base + column] += left * other.data[right_base + column]
        if single:
            import struct
            data = [struct.unpack("f", struct.pack("f", value))[0] for value in data]
        shape = [*leading, self.shape[-2]]
        if not vector:
            shape.append(columns)
        return _FaberTensor(data, shape)

    def gather(self, ids):
        count = self._element_count(ids.shape)
        rest = self.shape[1:]
        row_size = self._element_count(rest)
        rows = self.shape[0] if self.shape else 0
        output = []
        for index in range(count):
            row = ids.data[index]
            if not isinstance(row, int) or row < 0 or row >= rows:
                raise FaberTrap(self._error("gather_index"), {trap_class})
            start = row * row_size
            output.extend(self.data[start:start + row_size])
        return _FaberTensor(output, [count, *rest])

    def slice(self, indices):
        # One slot per axis, as `sectio_nd_strided` reads it: a mapping
        # slices (`lo`, `hi`, optional `step`, and the range kind) and keeps
        # its axis, an integer drops its axis at that coordinate.
        rank = len(self.shape)
        specs = list(indices)
        if len(specs) != rank:
            raise FaberTrap(self._error("accipe"), {trap_class})
        strides = [1] * rank
        for axis in range(rank - 2, -1, -1):
            strides[axis] = strides[axis + 1] * self.shape[axis + 1]
        picks = []
        extents = []
        for axis, spec in enumerate(specs):
            if isinstance(spec, dict):
                step = spec.get("step", 1)
                if step <= 0:
                    raise FaberTrap(self._error("accipe"), {trap_class})
                start = spec["lo"]
                end = spec["hi"] + (1 if spec["inclusive"] else 0)
                if start < 0 or end < start or end > self.shape[axis]:
                    raise FaberTrap(self._error("accipe"), {trap_class})
                picks.append(list(range(start, end, step)))
                extents.append(len(picks[axis]))
            else:
                if spec < 0 or spec >= self.shape[axis]:
                    raise FaberTrap(self._error("accipe"), {trap_class})
                picks.append([spec])
        count = self._element_count(extents)
        output = []
        for linear in range(count):
            remainder = linear
            coordinate = [0] * rank
            for axis in range(rank - 1, -1, -1):
                if isinstance(specs[axis], dict):
                    size = len(picks[axis])
                    coordinate[axis] = picks[axis][remainder % size]
                    remainder = remainder // size
                else:
                    coordinate[axis] = picks[axis][0]
            offset = sum(
                value * stride for value, stride in zip(coordinate, strides)
            )
            output.append(self.data[offset])
        return _FaberTensor(output, extents)

    def transpose(self):
        if len(self.shape) <= 1:
            return _FaberTensor(self.data, self.shape, self._store_policy)
        if len(self.shape) != 2:
            raise FaberTrap(self._error("transpose_rank"), {trap_class})
        rows, columns = self.shape
        data = [None] * (rows * columns)
        for column in range(columns):
            for row in range(rows):
                data[column * rows + row] = self.data[row * columns + column]
        return _FaberTensor(data, [columns, rows], self._store_policy)

    def softmax(self):
        if not self.data or not self.shape:
            raise FaberTrap(self._error("softmax_empty"), {trap_class})
        last_dim = self.shape[-1]
        batch = len(self.data) // last_dim
        output = [0.0] * len(self.data)
        for batch_index in range(batch):
            base = batch_index * last_dim
            row = [float(value) for value in self.data[base:base + last_dim]]
            if any(not _faber_tensor_math.isfinite(value) for value in row):
                raise FaberTrap(self._error("softmax_nonfinite"), {trap_class})
            maximum = max(row)
            exps = [_faber_tensor_math.exp(value - maximum) for value in row]
            total = sum(exps)
            output[base:base + last_dim] = [value / total for value in exps]
        return _FaberTensor(output, self.shape)

    def relu(self):
        output = []
        for value in self.data:
            if not isinstance(value, (int, float)):
                raise FaberTrap(self._error("relu_element_type"), {trap_class})
            output.append(0 if value != value else max(value, 0))
        return _FaberTensor(output, self.shape)


def _faber_tensor_slice(tensor, indices):
    # A rank-one tensor rides a Python list, so a rank-one slice stays one.
    if not isinstance(tensor, _FaberTensor):
        tensor = _FaberTensor(tensor, [len(tensor)])
    result = tensor.slice(indices)
    return result.data if len(result.shape) == 1 else result


def _faber_edge_policy(policy_class):
    policy = policy_class()
    return {"remap": policy.remap, "transform": getattr(policy, "transform", None)}


def _faber_tensor_flat(value):
    return value.flatten() if isinstance(value, _FaberTensor) else list(value)


def _faber_tensor_to_sparse(source, fallback_shape, zero):
    if isinstance(source, _FaberTensor):
        shape = source.shape
        data = source.flatten()
    else:
        shape = fallback_shape
        data = list(source)
    expected = _FaberTensor._element_count(shape)
    if len(data) != expected:
        raise FaberTrap(
            _FaberTensor._error("conversion_count_mismatch").format(
                expected=expected, actual=len(data)
            ), {trap_class})
    cells = {}
    coordinates = __import__("itertools").product(*(range(dim) for dim in shape))
    for coordinate, value in zip(coordinates, data):
        if value != zero:
            cells[tuple(coordinate)] = value
    return cells


def _faber_sparse_to_tensor(cells, shape, zero, store_policy=None):
    coordinates = __import__("itertools").product(*(range(dim) for dim in shape))
    data = [cells.get(coordinate, zero) for coordinate in coordinates]
    if len(shape) == 1:
        return [store_policy(value) for value in data] if store_policy else data
    return _FaberTensor.from_flat(data, shape, store_policy)


def _faber_tensor_list_coordinate(indices):
    if isinstance(indices, (list, tuple)):
        return indices[0] if len(indices) == 1 else None
    return indices


def _faber_tensor_list_read(values, indices):
    index = _faber_tensor_list_coordinate(indices)
    if index is None or index < 0 or index >= len(values):
        raise FaberTrap(_FABER_TENSOR_ERRORS["accipe"], {trap_class})
    return values[index]


def _faber_tensor_list_get(values, indices):
    # Method form: an out-of-range read reports on the error channel.
    index = _faber_tensor_list_coordinate(indices)
    if index is None or index < 0 or index >= len(values):
        raise FaberError(_FABER_TENSOR_ERRORS["accipe"])
    return values[index]


def _faber_tensor_list_write(values, indices, value):
    # Method form: an out-of-range store reports on the error channel.
    index = _faber_tensor_list_coordinate(indices)
    if index is None or index < 0 or index >= len(values):
        raise FaberError(_FABER_TENSOR_ERRORS["ponde"])
    values[index] = value


def _faber_tensor_list_store(values, indices, value):
    # Bracket form: an out-of-range store dies with the read's trap.
    index = _faber_tensor_list_coordinate(indices)
    if index is None or index < 0 or index >= len(values):
        raise FaberTrap(_FABER_TENSOR_ERRORS["ponde"], {trap_class})
    values[index] = value
