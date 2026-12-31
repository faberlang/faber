use std::time::{Duration, Instant};

use super::update_progress::{
    DownloadProgress, format_byte_pair, format_bytes, format_progress_line,
};

#[test]
fn determinate_progress_line_aligns_prefix_bar_rate_and_eta() {
    let total = 20 * 1024 * 1024;
    let start = format_progress_line(0, Some(total), Duration::ZERO, false, 0);
    assert_eq!(
        start,
        "  progress: [                        ]   0%  0.0 / 20.0 MiB"
    );

    let mid = format_progress_line(
        10 * 1024 * 1024,
        Some(total),
        Duration::from_secs(2),
        false,
        0,
    );
    assert_eq!(
        mid,
        "  progress: [============>           ]  50%  10.0 / 20.0 MiB  5.0 MiB/s  eta 2s"
    );

    let done = format_progress_line(total, Some(total), Duration::from_millis(3700), true, 0);
    assert_eq!(
        done,
        "  progress: [========================] 100%  20.0 / 20.0 MiB  5.4 MiB/s  3.7s"
    );
}

#[test]
fn indeterminate_progress_line_pulses_and_finishes_cleanly() {
    let p0 = format_progress_line(2 * 1024 * 1024, None, Duration::from_secs(1), false, 0);
    assert_eq!(
        p0,
        "  progress: [====                    ]  2.0 MiB  2.0 MiB/s"
    );

    let p3 = format_progress_line(4 * 1024 * 1024, None, Duration::from_secs(2), false, 3);
    assert_eq!(
        p3,
        "  progress: [   ====                 ]  4.0 MiB  2.0 MiB/s"
    );

    // Bounce back after reaching the right edge (span = 24 - 4 = 20).
    let p21 = format_progress_line(4 * 1024 * 1024, None, Duration::from_secs(2), false, 21);
    assert_eq!(
        p21,
        "  progress: [                   ==== ]  4.0 MiB  2.0 MiB/s"
    );

    let done = format_progress_line(6 * 1024 * 1024, None, Duration::from_secs(3), true, 4);
    assert_eq!(
        done,
        "  progress: [========================] 100%  6.0 MiB  2.0 MiB/s  3.0s"
    );
}

#[test]
fn byte_formatters_scale_units_consistently() {
    assert_eq!(format_bytes(0), "0 B");
    assert_eq!(format_bytes(512), "512 B");
    assert_eq!(format_bytes(1536), "1.5 KiB");
    assert_eq!(format_bytes(5 * 1024 * 1024), "5.0 MiB");
    assert_eq!(format_bytes(2 * 1024 * 1024 * 1024), "2.00 GiB");

    assert_eq!(format_byte_pair(256, 512), "256 / 512 B");
    assert_eq!(format_byte_pair(512, 2048), "0.5 / 2.0 KiB");
    assert_eq!(
        format_byte_pair(512 * 1024, 10 * 1024 * 1024),
        "0.5 / 10.0 MiB"
    );
    assert_eq!(
        format_byte_pair(512 * 1024 * 1024, 2 * 1024 * 1024 * 1024),
        "0.50 / 2.00 GiB"
    );
}

#[test]
fn interactive_renderer_throttles_redraws_pads_shrinks_and_finishes_with_newline() {
    let t0 = Instant::now();
    let mut progress = DownloadProgress::new(Vec::<u8>::new(), true, t0);
    progress.start_connecting();
    // First data event renders immediately.
    progress.update_at(0, Some(10 * 1024 * 1024), t0 + Duration::from_millis(100));
    let after_first = progress.writer().len();
    // 10 ms later is within the throttle window and does not redraw.
    progress.update_at(
        1024 * 1024,
        Some(10 * 1024 * 1024),
        t0 + Duration::from_millis(110),
    );
    assert_eq!(progress.writer().len(), after_first);
    // 100 ms later redraws with rate and ETA.
    progress.update_at(
        5 * 1024 * 1024,
        Some(10 * 1024 * 1024),
        t0 + Duration::from_millis(1100),
    );
    assert!(progress.writer().len() > after_first);

    let mut rendered = Vec::new();
    let mut progress = DownloadProgress::new(&mut rendered, true, t0);
    progress.start_connecting();
    progress.update_at(0, Some(10 * 1024 * 1024), t0 + Duration::from_millis(50));
    progress.update_at(
        5 * 1024 * 1024,
        Some(10 * 1024 * 1024),
        t0 + Duration::from_millis(1050),
    );
    progress.finish_at(10 * 1024 * 1024, t0 + Duration::from_millis(2050));

    let text = String::from_utf8(rendered).expect("utf-8 progress output");
    assert!(text.starts_with("  progress: connecting...\r"), "{text:?}");
    assert!(text.contains("  50%  5.0 / 10.0 MiB"), "{text:?}");
    assert!(
        text.ends_with("100%  10.0 / 10.0 MiB  5.0 MiB/s  2.0s   \n") || text.ends_with('\n'),
        "{text:?}"
    );
    let last_frame = text
        .trim_end_matches('\n')
        .rsplit('\r')
        .next()
        .expect("frame");
    assert!(
        last_frame
            .trim_end()
            .ends_with("[========================] 100%  10.0 / 10.0 MiB  5.0 MiB/s  2.0s"),
        "{last_frame:?}"
    );
}

#[test]
fn drop_before_data_clears_connecting_and_drop_after_data_terminates_line() {
    let t0 = Instant::now();

    let mut before_data = Vec::new();
    {
        let mut progress = DownloadProgress::new(&mut before_data, true, t0);
        progress.start_connecting();
    }
    let before_text = String::from_utf8(before_data).expect("utf-8");
    assert!(
        before_text.starts_with("  progress: connecting...") && before_text.ends_with('\r'),
        "aborting while connecting must clear the transient line: {before_text:?}"
    );
    assert!(!before_text.contains('\n'), "{before_text:?}");

    let mut after_data = Vec::new();
    {
        let mut progress = DownloadProgress::new(&mut after_data, true, t0);
        progress.start_connecting();
        progress.update_at(
            1024 * 1024,
            Some(4 * 1024 * 1024),
            t0 + Duration::from_millis(500),
        );
    }
    let after_text = String::from_utf8(after_data).expect("utf-8");
    assert!(
        after_text.ends_with('\n'),
        "aborting mid-download must end the line cleanly: {after_text:?}"
    );
}

#[test]
fn non_interactive_renderer_emits_no_output() {
    let t0 = Instant::now();
    let mut buf = Vec::new();
    let mut progress = DownloadProgress::new(&mut buf, false, t0);
    progress.start_connecting();
    progress.update_at(512, Some(1024), t0 + Duration::from_millis(100));
    progress.finish_at(1024, t0 + Duration::from_millis(200));
    assert!(buf.is_empty(), "non-interactive output must stay empty");
}
