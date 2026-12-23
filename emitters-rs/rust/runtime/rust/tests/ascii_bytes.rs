//! Verify that unbounded `Ascii::as_bytes` borrows the initialized prefix without copying.

use faber::Ascii;

#[test]
fn as_bytes_borrows_initialized_prefixes_without_copy() {
    let empty = Ascii::new("");
    assert_eq!(empty.as_bytes(), b"");
    assert_eq!(
        empty.as_bytes().as_ptr(),
        empty.as_ref().as_bytes().as_ptr()
    );

    let inline = Ascii::new("hello");
    assert_eq!(inline.as_bytes(), b"hello");
    assert_eq!(
        inline.as_bytes().as_ptr(),
        inline.as_ref().as_bytes().as_ptr()
    );

    let heap_text = "abcdefghijklmnopqrstuvwxyz0123456789";
    let heap = Ascii::new(heap_text);
    assert_eq!(heap.as_bytes(), heap_text.as_bytes());
    assert_eq!(heap.as_bytes().as_ptr(), heap.as_ref().as_bytes().as_ptr());

    let scalar = Ascii::from_char('é');
    assert_eq!(scalar.as_bytes(), "é".as_bytes());
    assert_eq!(
        scalar.as_bytes().as_ptr(),
        scalar.as_ref().as_bytes().as_ptr()
    );

    let byte = Ascii::from_byte(b'A');
    assert_eq!(byte.as_bytes(), b"A");
    assert_eq!(byte.as_bytes().as_ptr(), byte.as_ref().as_bytes().as_ptr());
}
