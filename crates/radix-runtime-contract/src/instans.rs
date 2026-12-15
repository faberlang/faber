//! Radix-owned `instans` runtime — absolute point-in-time with a precision
//! contract.
//!
//! Mirrors `faber::instans`. This crate is the authority; the runtime copy
//! is expected to become a generated or committed artifact. Every precision
//! variant stores `i64` nanoseconds since the Unix epoch; the precision
//! parameter declares how many trailing digits are meaningful
//! (significant-figure semantics), not a different storage width. Values are
//! truncated to their declared precision once, at construction, and every
//! later operation works on already-truncated nanos — so an instant never
//! carries sub-precision bits that a later compare would have to ignore.
//!
//! Unlike the runtime original, this copy carries no `Valor` coupling: the
//! runner extracts instans values from concrete `Value` via
//! `Instans::from_rfc3339` and `Instans::from_epoch_integer`. Other
//! targets port these rules rather than linking this crate: see
//! external emitter plugins such as `faber-emit-python`.
//!
//! Everything here is pure: parsing returns `None` for malformed or
//! out-of-range input, arithmetic is checked or saturating, and nothing
//! reads the clock, a file, or a locale.

const NANOS_PER_SECOND: i64 = 1_000_000_000;
const NANOS_PER_MILLI: i64 = 1_000_000;
const NANOS_PER_MICRO: i64 = 1_000;
const SECONDS_PER_MINUTE: i64 = 60;
const SECONDS_PER_HOUR: i64 = 3_600;
const NANOS_PER_DAY: i64 = SECONDS_PER_HOUR * 24 * NANOS_PER_SECOND;

/// Declared precision (`praecisio`) for an [`Instans`] value.
///
/// Variant order is coarse→fine and matches the C ABI `INSTANS_PRECISION_*`
/// values (0..=3). The derived [`Ord`] and every coarser-operand compare
/// depend on that order: the coarser of two precisions is the `min`, so
/// reordering the variants would silently change comparison results.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InstansPraecisio {
    /// Bare `instans` — second granularity (Unix time default).
    Secunda,
    /// Millisecond granularity (`instans<ms>`).
    Millisecunda,
    /// Microsecond granularity (`instans<us>`).
    Microsecunda,
    /// Nanosecond granularity (`instans<ns>`).
    Nanosecunda,
}

impl InstansPraecisio {
    /// Nanosecond modulus for this precision: the width of one bucket. The
    /// finer bits of a value are its remainder against this width, and they
    /// are zeroed by [`Self::truncate_nanos`], never rounded.
    #[must_use]
    pub fn modulus_nanos(self) -> i64 {
        match self {
            Self::Secunda => NANOS_PER_SECOND,
            Self::Millisecunda => NANOS_PER_MILLI,
            Self::Microsecunda => NANOS_PER_MICRO,
            Self::Nanosecunda => 1,
        }
    }

    /// Zero sub-precision bits per the contract.
    ///
    /// WHY: Euclidean bucket arithmetic — pre-epoch values must truncate toward
    /// earlier buckets, not toward zero (which would snap `-1ms` to epoch).
    #[must_use]
    pub fn truncate_nanos(self, nanos: i64) -> i64 {
        let modulus = self.modulus_nanos();
        nanos.div_euclid(modulus) * modulus
    }

    /// RFC3339 fractional-digit count for emit (no fabricated sub-precision digits).
    fn fraction_digits(self) -> usize {
        match self {
            Self::Secunda => 0,
            Self::Millisecunda => 3,
            Self::Microsecunda => 6,
            Self::Nanosecunda => 9,
        }
    }
}

/// Absolute instant stored as nanoseconds since Unix epoch.
///
/// [`PartialEq`] and [`Ord`] compare the stored `(nanos, praecisio)` pair, so
/// `==` and `cmp` agree: two instants are equal only when both the truncated
/// nanos and the declared precision match, and ordering breaks ties on the
/// precision (the derived order compares `nanos` first, then the enum's
/// coarse→fine order). The coarser-precision compare that ignores the finer
/// operand's sub-precision digits is [`Instans::cmp_at_coarser`] (with its
/// [`Instans::partial_cmp_at_coarser`] alias).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Instans {
    // Already truncated to `praecisio` by every constructor; readers never
    // see sub-precision bits.
    nanos: i64,
    // Declared precision; the second comparison key and the coarser-operand
    // rule of `cmp_at_coarser`.
    praecisio: InstansPraecisio,
}

impl Instans {
    /// Build an instant from raw epoch nanoseconds, truncating sub-precision
    /// bits (toward the earlier bucket for pre-epoch values; see
    /// [`InstansPraecisio::truncate_nanos`]). Every other constructor goes
    /// through here, which is what makes the truncate-once contract hold.
    #[must_use]
    pub fn from_nanos(nanos: i64, praecisio: InstansPraecisio) -> Self {
        Self {
            nanos: praecisio.truncate_nanos(nanos),
            praecisio,
        }
    }

    /// Build from epoch seconds. The multiplication saturates on overflow —
    /// an out-of-range epoch lands on the `i64` nanosecond extremes instead
    /// of failing — and the result is then truncated to `praecisio`.
    #[must_use]
    pub fn from_epoch_seconds(seconds: i64, praecisio: InstansPraecisio) -> Self {
        Self::from_nanos(seconds.saturating_mul(NANOS_PER_SECOND), praecisio)
    }

    /// Build from epoch milliseconds; saturating multiplication, then
    /// truncation, as [`Self::from_epoch_seconds`].
    #[must_use]
    pub fn from_epoch_millis(millis: i64, praecisio: InstansPraecisio) -> Self {
        Self::from_nanos(millis.saturating_mul(NANOS_PER_MILLI), praecisio)
    }

    /// Build from epoch microseconds; saturating multiplication, then
    /// truncation, as [`Self::from_epoch_seconds`].
    #[must_use]
    pub fn from_epoch_micros(micros: i64, praecisio: InstansPraecisio) -> Self {
        Self::from_nanos(micros.saturating_mul(NANOS_PER_MICRO), praecisio)
    }

    /// Parse an RFC3339 wire string into an instant at the requested precision.
    ///
    /// Returns `None` when the text is not one of the forms `parse_rfc3339`
    /// accepts; the offset spellings it takes are wider than strict RFC3339.
    /// The parsed value is truncated to `praecisio` like every constructor,
    /// so digits finer than the precision are dropped, not kept hidden.
    #[must_use]
    pub fn from_rfc3339(text: &str, praecisio: InstansPraecisio) -> Option<Self> {
        let nanos = parse_rfc3339(text)?;
        Some(Self::from_nanos(nanos, praecisio))
    }

    /// Build an instant from an epoch integer interpreted in the requested
    /// precision's native units (seconds/ms/us/ns). Note the integer's unit
    /// follows the precision, not a fixed scale: `from_epoch_integer(5, ms)`
    /// is five milliseconds after the epoch.
    #[must_use]
    pub fn from_epoch_integer(epoch: i64, praecisio: InstansPraecisio) -> Self {
        match praecisio {
            InstansPraecisio::Secunda => Self::from_epoch_seconds(epoch, praecisio),
            InstansPraecisio::Millisecunda => Self::from_epoch_millis(epoch, praecisio),
            InstansPraecisio::Microsecunda => Self::from_epoch_micros(epoch, praecisio),
            InstansPraecisio::Nanosecunda => Self::from_nanos(epoch, praecisio),
        }
    }

    /// The stored nanoseconds since the Unix epoch, already truncated to the
    /// declared precision.
    #[must_use]
    pub fn nanos(&self) -> i64 {
        self.nanos
    }

    /// The epoch count in this precision's native unit: the exact inverse of
    /// [`Self::from_epoch_integer`]'s unit rule. Stored nanos are already
    /// truncated to this precision, so the division never rounds for any
    /// constructor path.
    #[must_use]
    pub fn to_epoch_integer(self) -> i64 {
        self.nanos.div_euclid(self.praecisio.modulus_nanos())
    }

    /// The declared precision of this instant.
    #[must_use]
    pub fn praecisio(&self) -> InstansPraecisio {
        self.praecisio
    }

    /// Re-tag at a new precision, applying truncation when narrowing.
    ///
    /// Widening never invents digits: the finer bits stay zero because they
    /// were zeroed at construction. Narrowing then widening loses the
    /// dropped digits permanently — precision removed is not restored.
    #[must_use]
    pub fn ad_praecisionem(self, praecisio: InstansPraecisio) -> Self {
        Self::from_nanos(self.nanos, praecisio)
    }

    /// [`Self::cmp_at_coarser`] in the `PartialOrd` shape, for callers that
    /// mix both compare styles.
    #[must_use]
    pub fn partial_cmp_at_coarser(self, other: Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp_at_coarser(other))
    }

    /// Three-way compare at the coarser operand precision; the only coarser
    /// compare. Both sides are truncated to that precision first, so digits
    /// finer than the coarser operand's declared precision never affect the
    /// result — two instants in the same bucket compare equal here even when
    /// their stored nanos differ.
    #[must_use]
    pub fn cmp_at_coarser(self, other: Self) -> std::cmp::Ordering {
        let praecisio = self.praecisio.min(other.praecisio);
        let lhs = praecisio.truncate_nanos(self.nanos);
        let rhs = praecisio.truncate_nanos(other.nanos);
        lhs.cmp(&rhs)
    }

    /// Emit RFC3339 UTC (`Z`) at the value's declared precision, with
    /// exactly the precision's fraction-digit count: a millisecond value
    /// prints three digits, never nine.
    #[must_use]
    pub fn to_rfc3339(self) -> String {
        format_rfc3339_utc(self.nanos, self.praecisio)
    }
}

/// Parse RFC3339 datetimes to nanoseconds since Unix epoch (UTC storage).
///
/// EDGE: accepts `T` / `t` between date and time, and a `Z` / `z` zone or a
/// numeric offset `±HH:MM` / `±HHMM` / `±HH`; rejects a missing offset and named
/// zones. Fraction digits past nine are dropped (nanosecond storage).
fn parse_rfc3339(input: &str) -> Option<i64> {
    let (date, rest) = input.split_once('T').or_else(|| input.split_once('t'))?;
    let (year, month, day) = parse_date(date)?;
    let (hour, minute, second, fraction_nanos, offset_minutes) = parse_time_and_offset(rest)?;
    validate_civil_date(year, month, day)?;
    validate_time_of_day(hour, minute, second)?;

    // The fields above describe a wall clock in the offset's zone; subtract
    // the offset to store UTC, which is the one canonical form every instant
    // keeps.
    let local_nanos = civil_datetime_nanos(year, month, day, hour, minute, second, fraction_nanos)?;
    let offset_nanos = i64::from(offset_minutes)
        .checked_mul(SECONDS_PER_MINUTE)?
        .checked_mul(NANOS_PER_SECOND)?;
    local_nanos.checked_sub(offset_nanos)
}

/// Civil date-time plus fraction to epoch nanos, with every step checked —
/// absurd inputs fail as `None` instead of wrapping into a plausible instant.
fn civil_datetime_nanos(
    year: i32,
    month: u32,
    day: u32,
    hour: u32,
    minute: u32,
    second: u32,
    fraction_nanos: i64,
) -> Option<i64> {
    let day_nanos = days_from_civil(year, month, day).checked_mul(NANOS_PER_DAY)?;
    let seconds_of_day = i64::from(hour)
        .checked_mul(SECONDS_PER_HOUR)?
        .checked_add(i64::from(minute).checked_mul(SECONDS_PER_MINUTE)?)?
        .checked_add(i64::from(second))?;
    let time_nanos = seconds_of_day
        .checked_mul(NANOS_PER_SECOND)?
        .checked_add(fraction_nanos)?;
    day_nanos.checked_add(time_nanos)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn format_rfc3339_utc(nanos: i64, praecisio: InstansPraecisio) -> String {
    use std::fmt::Write as _;

    // Euclidean division and remainder split pre-epoch values correctly:
    // day_index rounds toward minus infinity and nanos_of_day stays in
    // 0..NANOS_PER_DAY, so the time-of-day fields are never negative.
    let truncated = praecisio.truncate_nanos(nanos);
    let day_index = truncated.div_euclid(NANOS_PER_DAY);
    let nanos_of_day = truncated.rem_euclid(NANOS_PER_DAY);
    let (year, month, day) = civil_from_days(day_index);
    let secs_of_day = (nanos_of_day / NANOS_PER_SECOND) as u32;
    let nanos_remainder = (nanos_of_day % NANOS_PER_SECOND) as u32;
    let hour = secs_of_day / SECONDS_PER_HOUR as u32;
    let minute = (secs_of_day % SECONDS_PER_HOUR as u32) / SECONDS_PER_MINUTE as u32;
    let second = secs_of_day % SECONDS_PER_MINUTE as u32;

    let mut out = format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}");
    let digits = praecisio.fraction_digits();
    if digits > 0 {
        // Scaling down before printing keeps the digit count exact: the
        // fraction is the leading `digits` digits of the nanosecond count,
        // zero-padded, so `.5s` prints as `.500`, never `.5`.
        let fraction = nanos_remainder / 10u32.pow(9 - digits as u32);
        out.push('.');
        // Infallible: writing into a String cannot fail; `.ok()` only
        // discards the unused Result.
        write!(out, "{fraction:0digits$}").ok();
    }
    out.push('Z');
    out
}

/// Parse `YYYY-MM-DD` (exactly; no compact or two-digit-year form).
fn parse_date(date: &str) -> Option<(i32, u32, u32)> {
    if date.len() != 10 {
        return None;
    }
    let year: i32 = date.get(0..4)?.parse().ok()?;
    expect_char(date, 4, b'-')?;
    let month: u32 = date.get(5..7)?.parse().ok()?;
    expect_char(date, 7, b'-')?;
    let day: u32 = date.get(8..10)?.parse().ok()?;
    Some((year, month, day))
}

/// Parse `HH:MM:SS[.fraction]<offset>`; a fraction needs at least one digit,
/// and further digits past nine are dropped by the padding below.
fn parse_time_and_offset(rest: &str) -> Option<(u32, u32, u32, i64, i32)> {
    if rest.len() < 8 {
        return None;
    }
    let hour: u32 = rest.get(0..2)?.parse().ok()?;
    expect_char(rest, 2, b':')?;
    let minute: u32 = rest.get(3..5)?.parse().ok()?;
    expect_char(rest, 5, b':')?;
    let second: u32 = rest.get(6..8)?.parse().ok()?;
    let mut cursor = 8;
    let fraction_nanos = if rest.as_bytes().get(cursor) == Some(&b'.') {
        cursor += 1;
        let start = cursor;
        while cursor < rest.len() && rest.as_bytes()[cursor].is_ascii_digit() {
            cursor += 1;
        }
        if start == cursor {
            return None;
        }
        let digits = &rest[start..cursor];
        // Right-pad to nine digits so the digits keep their place value:
        // `.5` is 500ms (5e8 ns), not 5ns. Truncating to nine drops
        // finer-than-nanosecond digits, matching nanosecond storage.
        let padded = format!("{digits:0<9}");
        padded.get(0..9)?.parse().ok()?
    } else {
        0
    };
    let offset_minutes = parse_offset(&rest[cursor..])?;
    Some((hour, minute, second, fraction_nanos, offset_minutes))
}

/// Offset east of UTC in whole minutes (`+04:00` → `240`).
///
/// `Z`, `z`, `+00:00` and `-00:00` all mean zero: the RFC3339 distinction
/// between a known and an unknown-zero offset is not kept. An empty zone
/// (a missing offset) is rejected, so a naive local time is never silently
/// stored as UTC.
fn parse_offset(zone: &str) -> Option<i32> {
    if zone.is_empty() {
        return None;
    }
    match zone {
        "Z" | "z" | "+00:00" | "-00:00" => Some(0),
        _ => parse_numeric_offset(zone),
    }
}

#[allow(clippy::cast_possible_wrap)]
fn parse_numeric_offset(zone: &str) -> Option<i32> {
    let sign = match zone.as_bytes().first()? {
        b'+' => 1i32,
        b'-' => -1i32,
        _ => return None,
    };
    let rest = &zone[1..];
    let minutes = if let Some((hours, mins)) = rest.split_once(':') {
        offset_hhmm_minutes(
            parse_two_ascii_digits(hours)?,
            parse_two_ascii_digits(mins)?,
        )?
    } else if rest.len() == 4 {
        offset_hhmm_minutes(
            parse_two_ascii_digits(rest.get(0..2)?)?,
            parse_two_ascii_digits(rest.get(2..4)?)?,
        )?
    } else if rest.len() == 2 {
        offset_hhmm_minutes(parse_two_ascii_digits(rest)?, 0)?
    } else {
        return None;
    };
    Some(sign * minutes as i32)
}

fn parse_two_ascii_digits(text: &str) -> Option<u32> {
    let bytes = text.as_bytes();
    if bytes.len() != 2 || !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    text.parse().ok()
}

/// Whole minutes of an offset from its hour/minute fields, rejecting the
/// out-of-range pieces (`+25:00`, `+00:99`) rather than clamping them.
fn offset_hhmm_minutes(hour: u32, minute: u32) -> Option<u32> {
    if hour > 23 || minute > 59 {
        return None;
    }
    Some(hour * 60 + minute)
}

fn expect_char(input: &str, index: usize, expected: u8) -> Option<()> {
    match input.as_bytes().get(index) {
        Some(&ch) if ch == expected => Some(()),
        _ => None,
    }
}

/// Reject month 0 or 13+, and days past the month's length (leap February
/// included): a plausible-looking date like `2023-02-30` fails instead of
/// rolling into March.
fn validate_civil_date(year: i32, month: u32, day: u32) -> Option<()> {
    if !(1..=12).contains(&month) {
        return None;
    }
    let max_day = days_in_month(year, month);
    if !(1..=max_day).contains(&day) {
        return None;
    }
    Some(())
}

/// Reject leap-second spellings (`23:59:60`) along with ordinary range
/// errors: seconds run 0..=59, always.
fn validate_time_of_day(hour: u32, minute: u32, second: u32) -> Option<()> {
    if hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    Some(())
}

fn days_in_month(year: i32, month: u32) -> u32 {
    const DAYS: [u32; 12] = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let mut days = DAYS[(month - 1) as usize];
    if month == 2 && is_leap_year(year) {
        days += 1;
    }
    days
}

/// Proleptic Gregorian leap rule, applied to any year in `i32` range (there
/// is no year-zero gap: the calendar extends backward indefinitely).
fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

/// Days from 1970-01-01 to the given civil date (Howard Hinnant).
///
/// Era arithmetic over 400-year blocks: the shift by `month <= 2` moves the
/// leap day to the end of the civil year, so a single divide-by-5 day-of-year
/// formula covers every month without a lookup loop.
#[allow(clippy::cast_possible_wrap)]
fn days_from_civil(year: i32, month: u32, day: u32) -> i64 {
    let mut y = year;
    y -= i32::from(month <= 2);
    let era = (if y >= 0 { y } else { y - 399 }) / 400;
    let yoe = y - era * 400;
    let month_i = month as i32;
    let day_i = day as i32;
    let doy = (153 * (if month > 2 { month_i - 3 } else { month_i + 9 }) + 2) / 5 + day_i - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    i64::from(era) * 146_097 + i64::from(doe) - 719_468
}

/// Civil date from days since 1970-01-01 (Howard Hinnant).
///
/// The exact inverse of [`days_from_civil`]: the same era arithmetic, run
/// backwards, so a date formatted after parsing round-trips to the same day
/// for any `i64` day index that fits the year arithmetic.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
fn civil_from_days(z: i64) -> (i32, u32, u32) {
    let z = z + 719_468;
    let era = (if z >= 0 { z } else { z - 146_096 }) / 146_097;
    let doe = (z - era * 146_097) as u32;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let mut y = yoe as i32 + (era * 400) as i32;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    if m <= 2 {
        y += 1;
    }
    (y, m, d)
}

#[cfg(test)]
#[path = "instans_test.rs"]
mod tests;
