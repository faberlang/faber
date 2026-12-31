//! Dump-spelling tests for collection operations.

use crate::MirCollectionOp;
use crate::dump::collection_op;

/// The checked byte view is its own operation in a dump, not the copy-out window.
#[test]
fn byte_view_names_itself_apart_from_slice() {
    assert_eq!(collection_op(MirCollectionOp::ByteView), "byte_view");
    assert_ne!(
        collection_op(MirCollectionOp::ByteView),
        collection_op(MirCollectionOp::Slice)
    );
}
