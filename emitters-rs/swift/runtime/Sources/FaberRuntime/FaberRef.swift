/// Identity-preserving carrier for mutable Faber references.
public final class FaberRef<T> {
    public var value: T

    public init(_ value: T) {
        self.value = value
    }
}
