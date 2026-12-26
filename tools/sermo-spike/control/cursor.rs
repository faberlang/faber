// Isolate the Rust emitter's actual lazy handler body from the channel transport.
include!("../target/answer.rs");

fn main() {
    let count: i64 = std::env::args().nth(1).unwrap().parse().unwrap();
    let start = std::time::Instant::now();
    let streams: Vec<_> = (0..count).map(__answer_0__faber_lazy).collect();
    let opened = start.elapsed();
    for i in 0..100 {
        for (id, stream) in streams.iter().enumerate() {
            assert_eq!(stream.try_next().unwrap(), Some(id as i64 * 100 + i));
        }
    }
    let elapsed = start.elapsed();
    for stream in &streams {
        assert_eq!(stream.try_next().unwrap(), None);
    }
    println!(
        "generators={count} open={opened:?} pull={:?}",
        elapsed - opened
    );
}
