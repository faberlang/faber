fn apply_twice<F: Fn(i32) -> i32>(x: i32, f: F) -> i32 {
    let first = f(x);
    f(first)
}

pub fn double_plus_one_twice(x: i32) -> i32 {
    apply_twice(x, |v| v * 2 + 1)
}

pub fn escaping_mutable_capture<'a>(acc: &'a mut i32) -> impl FnMut(i32) -> i32 + 'a {
    move |v| {
        *acc = *acc + v;
        *acc
    }
}
