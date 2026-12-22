; The `d64` carrier and its arithmetic for the LLVM KIR printer: the meaning of
; `radix_kir::decimal`, function for function.
;
; A `%kir.d` is a 128-bit two's-complement mantissa, the scale it is at and a
; sticky bad flag (0 or 1). Nothing here faults: an operation whose exact result
; leaves the 128-bit carrier, and a zero divisor, sets the flag, and the kernel
; tests it where a value lands (a store, a comparison, a conversion). The value
; of a bad decimal is unspecified. Every function is `alwaysinline` and only
; uses LLVM operations the GPU backends lower without a library call
; (`i128` add, multiply, divide and the overflow intrinsics).

%kir.d = type { i128, i32, i32 }

declare { i128, i1 } @llvm.smul.with.overflow.i128(i128, i128)
declare { i128, i1 } @llvm.sadd.with.overflow.i128(i128, i128)
declare { i128, i1 } @llvm.ssub.with.overflow.i128(i128, i128)

define internal %kir.d @kir.dec.make(i128 %v, i32 %s, i32 %b) alwaysinline {
entry:
  %a = insertvalue %kir.d undef, i128 %v, 0
  %c = insertvalue %kir.d %a, i32 %s, 1
  %d = insertvalue %kir.d %c, i32 %b, 2
  ret %kir.d %d
}

; 10^k for k <= 38.
define internal i128 @kir.dec.pow10(i32 %k) alwaysinline {
entry:
  br label %loop
loop:
  %r = phi i128 [ 1, %entry ], [ %r2, %loop ]
  %b = phi i128 [ 10, %entry ], [ %b2, %loop ]
  %e = phi i32 [ %k, %entry ], [ %e2, %loop ]
  %bit = and i32 %e, 1
  %odd = icmp ne i32 %bit, 0
  %rm = mul i128 %r, %b
  %r2 = select i1 %odd, i128 %rm, i128 %r
  %b2 = mul i128 %b, %b
  %e2 = lshr i32 %e, 1
  %done = icmp eq i32 %e2, 0
  br i1 %done, label %out, label %loop
out:
  ret i128 %r2
}

; The value times 10^k, the scale raised by k. A factor past the carrier and a
; product that leaves it are bad; zero stays zero at any scale. A scale that
; leaves u32 is bad too.
define internal %kir.d @kir.dec.mulk(%kir.d %a, i32 %k) alwaysinline {
entry:
  %v = extractvalue %kir.d %a, 0
  %s = extractvalue %kir.d %a, 1
  %bad = extractvalue %kir.d %a, 2
  %scale = add i32 %s, %k
  %wrapped = icmp ult i32 %scale, %k
  %big = icmp ugt i32 %k, 38
  %kk = select i1 %big, i32 0, i32 %k
  %p = call i128 @kir.dec.pow10(i32 %kk)
  %m = call { i128, i1 } @llvm.smul.with.overflow.i128(i128 %v, i128 %p)
  %mv = extractvalue { i128, i1 } %m, 0
  %ov = extractvalue { i128, i1 } %m, 1
  %vzero = icmp eq i128 %v, 0
  %vnz = xor i1 %vzero, true
  %unreach = and i1 %big, %vnz
  %fail0 = or i1 %unreach, %ov
  %fail = or i1 %fail0, %wrapped
  %failw = zext i1 %fail to i32
  %nb = or i32 %bad, %failw
  %r = call %kir.d @kir.dec.make(i128 %mv, i32 %scale, i32 %nb)
  ret %kir.d %r
}

; Strip trailing decimal zeros while the scale is above 8. A bad value is
; returned as it is.
define internal %kir.d @kir.dec.norm(%kir.d %a) alwaysinline {
entry:
  %v = extractvalue %kir.d %a, 0
  %s = extractvalue %kir.d %a, 1
  %bad = extractvalue %kir.d %a, 2
  %isbad = icmp ne i32 %bad, 0
  %low = icmp ule i32 %s, 8
  %keep = or i1 %isbad, %low
  br i1 %keep, label %done, label %nonzero
nonzero:
  %zero = icmp eq i128 %v, 0
  br i1 %zero, label %zeroed, label %loop
zeroed:
  %z = call %kir.d @kir.dec.make(i128 0, i32 8, i32 0)
  ret %kir.d %z
loop:
  %cv = phi i128 [ %v, %nonzero ], [ %nv, %strip ]
  %cs = phi i32 [ %s, %nonzero ], [ %ns, %strip ]
  %above = icmp ugt i32 %cs, 8
  %rem = srem i128 %cv, 10
  %divisible = icmp eq i128 %rem, 0
  %go = and i1 %above, %divisible
  br i1 %go, label %strip, label %stripped
strip:
  %nv = sdiv i128 %cv, 10
  %ns = sub i32 %cs, 1
  br label %loop
stripped:
  %r = call %kir.d @kir.dec.make(i128 %cv, i32 %cs, i32 0)
  ret %kir.d %r
done:
  ret %kir.d %a
}

define internal %kir.d @kir.dec.widen(i64 %w) alwaysinline {
entry:
  %v = sext i64 %w to i128
  %r = call %kir.d @kir.dec.make(i128 %v, i32 8, i32 0)
  ret %kir.d %r
}

; An integer (an i64, or a u64 zero-extended by the caller) at scale 8.
define internal %kir.d @kir.dec.from_int(i128 %w) alwaysinline {
entry:
  %v = mul i128 %w, 100000000
  %r = call %kir.d @kir.dec.make(i128 %v, i32 8, i32 0)
  ret %kir.d %r
}

define internal %kir.d @kir.dec.add(%kir.d %a, %kir.d %b) alwaysinline {
entry:
  %sa = extractvalue %kir.d %a, 1
  %sb = extractvalue %kir.d %b, 1
  %ba = extractvalue %kir.d %a, 2
  %bb = extractvalue %kir.d %b, 2
  %agt = icmp ugt i32 %sa, %sb
  %s = select i1 %agt, i32 %sa, i32 %sb
  %ka = sub i32 %s, %sa
  %kb = sub i32 %s, %sb
  %x = call %kir.d @kir.dec.mulk(%kir.d %a, i32 %ka)
  %y = call %kir.d @kir.dec.mulk(%kir.d %b, i32 %kb)
  %xv = extractvalue %kir.d %x, 0
  %yv = extractvalue %kir.d %y, 0
  %xb = extractvalue %kir.d %x, 2
  %yb = extractvalue %kir.d %y, 2
  %sum = call { i128, i1 } @llvm.sadd.with.overflow.i128(i128 %xv, i128 %yv)
  %sv = extractvalue { i128, i1 } %sum, 0
  %so = extractvalue { i128, i1 } %sum, 1
  %b1 = or i32 %ba, %bb
  %b2 = or i32 %b1, %xb
  %b3 = or i32 %b2, %yb
  %carried = icmp ne i32 %b3, 0
  %fail = or i1 %carried, %so
  %ok = call %kir.d @kir.dec.make(i128 %sv, i32 %s, i32 0)
  %n = call %kir.d @kir.dec.norm(%kir.d %ok)
  %bad = call %kir.d @kir.dec.make(i128 0, i32 %s, i32 1)
  %r = select i1 %fail, %kir.d %bad, %kir.d %n
  ret %kir.d %r
}

define internal %kir.d @kir.dec.sub(%kir.d %a, %kir.d %b) alwaysinline {
entry:
  %sa = extractvalue %kir.d %a, 1
  %sb = extractvalue %kir.d %b, 1
  %ba = extractvalue %kir.d %a, 2
  %bb = extractvalue %kir.d %b, 2
  %agt = icmp ugt i32 %sa, %sb
  %s = select i1 %agt, i32 %sa, i32 %sb
  %ka = sub i32 %s, %sa
  %kb = sub i32 %s, %sb
  %x = call %kir.d @kir.dec.mulk(%kir.d %a, i32 %ka)
  %y = call %kir.d @kir.dec.mulk(%kir.d %b, i32 %kb)
  %xv = extractvalue %kir.d %x, 0
  %yv = extractvalue %kir.d %y, 0
  %xb = extractvalue %kir.d %x, 2
  %yb = extractvalue %kir.d %y, 2
  %diff = call { i128, i1 } @llvm.ssub.with.overflow.i128(i128 %xv, i128 %yv)
  %dv = extractvalue { i128, i1 } %diff, 0
  %do = extractvalue { i128, i1 } %diff, 1
  %b1 = or i32 %ba, %bb
  %b2 = or i32 %b1, %xb
  %b3 = or i32 %b2, %yb
  %carried = icmp ne i32 %b3, 0
  %fail = or i1 %carried, %do
  %ok = call %kir.d @kir.dec.make(i128 %dv, i32 %s, i32 0)
  %n = call %kir.d @kir.dec.norm(%kir.d %ok)
  %bad = call %kir.d @kir.dec.make(i128 0, i32 %s, i32 1)
  %r = select i1 %fail, %kir.d %bad, %kir.d %n
  ret %kir.d %r
}

define internal %kir.d @kir.dec.mul(%kir.d %a, %kir.d %b) alwaysinline {
entry:
  %av = extractvalue %kir.d %a, 0
  %bv = extractvalue %kir.d %b, 0
  %sa = extractvalue %kir.d %a, 1
  %sb = extractvalue %kir.d %b, 1
  %ba = extractvalue %kir.d %a, 2
  %bb = extractvalue %kir.d %b, 2
  %scale = add i32 %sa, %sb
  %wrapped = icmp ult i32 %scale, %sa
  %m = call { i128, i1 } @llvm.smul.with.overflow.i128(i128 %av, i128 %bv)
  %mv = extractvalue { i128, i1 } %m, 0
  %mo = extractvalue { i128, i1 } %m, 1
  %b1 = or i32 %ba, %bb
  %carried = icmp ne i32 %b1, 0
  %fail0 = or i1 %carried, %mo
  %fail = or i1 %fail0, %wrapped
  %ok = call %kir.d @kir.dec.make(i128 %mv, i32 %scale, i32 0)
  %n = call %kir.d @kir.dec.norm(%kir.d %ok)
  %bad = call %kir.d @kir.dec.make(i128 0, i32 %scale, i32 1)
  %r = select i1 %fail, %kir.d %bad, %kir.d %n
  ret %kir.d %r
}

; The quotient of two magnitudes rounded half-even, as a signed mantissa; the
; result's second element is whether it left the carrier.
define internal { i128, i1 } @kir.dec.rhe(i1 %negative, i128 %q, i128 %r, i128 %d) alwaysinline {
entry:
  %rest = sub i128 %d, %r
  %nonzero = icmp ne i128 %r, 0
  %above = icmp ugt i128 %r, %rest
  %tie = icmp eq i128 %r, %rest
  %low = and i128 %q, 1
  %odd = icmp ne i128 %low, 0
  %tie_odd = and i1 %tie, %odd
  %up = or i1 %above, %tie_odd
  %round = and i1 %nonzero, %up
  %q1 = add i128 %q, 1
  %q2 = select i1 %round, i128 %q1, i128 %q
  %neg_fits = icmp ule i128 %q2, 170141183460469231731687303715884105728
  %pos_fits = icmp ult i128 %q2, 170141183460469231731687303715884105728
  %fits = select i1 %negative, i1 %neg_fits, i1 %pos_fits
  %nv = sub i128 0, %q2
  %v = select i1 %negative, i128 %nv, i128 %q2
  %res0 = insertvalue { i128, i1 } undef, i128 %v, 0
  %res = insertvalue { i128, i1 } %res0, i1 %fits, 1
  ret { i128, i1 } %res
}

define internal i128 @kir.dec.abs(i128 %v) alwaysinline {
entry:
  %neg = icmp slt i128 %v, 0
  %n = sub i128 0, %v
  %r = select i1 %neg, i128 %n, i128 %v
  ret i128 %r
}

define internal %kir.d @kir.dec.div(%kir.d %a, %kir.d %b) alwaysinline {
entry:
  %bv = extractvalue %kir.d %b, 0
  %sa = extractvalue %kir.d %a, 1
  %sb = extractvalue %kir.d %b, 1
  %ba = extractvalue %kir.d %a, 2
  %bb = extractvalue %kir.d %b, 2
  %agt = icmp ugt i32 %sa, %sb
  %s = select i1 %agt, i32 %sa, i32 %sb
  %zero = icmp eq i128 %bv, 0
  %k0 = add i32 %s, %sb
  %k1 = sub i32 %k0, %sa
  %lifted = icmp ult i32 %k0, %s
  %k = select i1 %lifted, i32 -1, i32 %k1
  %num = call %kir.d @kir.dec.mulk(%kir.d %a, i32 %k)
  %nv = extractvalue %kir.d %num, 0
  %nb = extractvalue %kir.d %num, 2
  %b1 = or i32 %ba, %bb
  %b2 = or i32 %b1, %nb
  %carried = icmp ne i32 %b2, 0
  %nmag = call i128 @kir.dec.abs(i128 %nv)
  %dmag0 = call i128 @kir.dec.abs(i128 %bv)
  %dmag = select i1 %zero, i128 1, i128 %dmag0
  %q = udiv i128 %nmag, %dmag
  %r = urem i128 %nmag, %dmag
  %nneg = icmp slt i128 %nv, 0
  %dneg = icmp slt i128 %bv, 0
  %negative = xor i1 %nneg, %dneg
  %rounded = call { i128, i1 } @kir.dec.rhe(i1 %negative, i128 %q, i128 %r, i128 %dmag)
  %rv = extractvalue { i128, i1 } %rounded, 0
  %rfits = extractvalue { i128, i1 } %rounded, 1
  %nofit = xor i1 %rfits, true
  %fail0 = or i1 %carried, %nofit
  %fail = or i1 %fail0, %zero
  %ok = call %kir.d @kir.dec.make(i128 %rv, i32 %s, i32 0)
  %n = call %kir.d @kir.dec.norm(%kir.d %ok)
  %bad = call %kir.d @kir.dec.make(i128 0, i32 %s, i32 1)
  %res = select i1 %fail, %kir.d %bad, %kir.d %n
  ret %kir.d %res
}

define internal %kir.d @kir.dec.neg(%kir.d %a) alwaysinline {
entry:
  %v = extractvalue %kir.d %a, 0
  %s = extractvalue %kir.d %a, 1
  %bad = extractvalue %kir.d %a, 2
  %min = icmp eq i128 %v, -170141183460469231731687303715884105728
  %minw = zext i1 %min to i32
  %nb = or i32 %bad, %minw
  %nv = sub i128 0, %v
  %r = call %kir.d @kir.dec.make(i128 %nv, i32 %s, i32 %nb)
  ret %kir.d %r
}

; The order of two decimals, -1, 0 or 1. The operands' own bad flags are not
; read. An operand too large to align decides by its sign.
define internal i32 @kir.dec.cmp(%kir.d %a, %kir.d %b) alwaysinline {
entry:
  %av = extractvalue %kir.d %a, 0
  %bv = extractvalue %kir.d %b, 0
  %sa = extractvalue %kir.d %a, 1
  %sb = extractvalue %kir.d %b, 1
  %agt = icmp ugt i32 %sa, %sb
  %s = select i1 %agt, i32 %sa, i32 %sb
  %ka = sub i32 %s, %sa
  %kb = sub i32 %s, %sb
  %a0 = call %kir.d @kir.dec.make(i128 %av, i32 %sa, i32 0)
  %b0 = call %kir.d @kir.dec.make(i128 %bv, i32 %sb, i32 0)
  %x = call %kir.d @kir.dec.mulk(%kir.d %a0, i32 %ka)
  %y = call %kir.d @kir.dec.mulk(%kir.d %b0, i32 %kb)
  %xv = extractvalue %kir.d %x, 0
  %yv = extractvalue %kir.d %y, 0
  %xbad = extractvalue %kir.d %x, 2
  %ybad = extractvalue %kir.d %y, 2
  %xo = icmp ne i32 %xbad, 0
  %yo = icmp ne i32 %ybad, 0
  %aneg = icmp slt i128 %av, 0
  %bneg = icmp slt i128 %bv, 0
  %xres = select i1 %aneg, i32 -1, i32 1
  %yres = select i1 %bneg, i32 1, i32 -1
  %lt = icmp slt i128 %xv, %yv
  %gt = icmp sgt i128 %xv, %yv
  %o1 = select i1 %gt, i32 1, i32 0
  %ordered = select i1 %lt, i32 -1, i32 %o1
  %r1 = select i1 %yo, i32 %yres, i32 %ordered
  %r = select i1 %xo, i32 %xres, i32 %r1
  ret i32 %r
}

; The value rounded half-even to scale 8; bad when it leaves i64.
define internal %kir.d @kir.dec.store(%kir.d %a) alwaysinline {
entry:
  %v = extractvalue %kir.d %a, 0
  %s = extractvalue %kir.d %a, 1
  %bad = extractvalue %kir.d %a, 2
  %above = icmp ugt i32 %s, 8
  br i1 %above, label %down, label %notdown
down:
  %k = sub i32 %s, 8
  %big = icmp ugt i32 %k, 38
  %kk = select i1 %big, i32 0, i32 %k
  %den = call i128 @kir.dec.pow10(i32 %kk)
  %mag = call i128 @kir.dec.abs(i128 %v)
  %q = udiv i128 %mag, %den
  %r = urem i128 %mag, %den
  %neg = icmp slt i128 %v, 0
  %rounded = call { i128, i1 } @kir.dec.rhe(i1 %neg, i128 %q, i128 %r, i128 %den)
  %dv = extractvalue { i128, i1 } %rounded, 0
  %dfits = extractvalue { i128, i1 } %rounded, 1
  %dnofit0 = xor i1 %dfits, true
  %intable = xor i1 %big, true
  %dnofit = and i1 %dnofit0, %intable
  %dw = zext i1 %dnofit to i32
  %dvz = select i1 %big, i128 0, i128 %dv
  br label %join
notdown:
  %below = icmp ult i32 %s, 8
  %up = sub i32 8, %s
  %upk = select i1 %below, i32 %up, i32 0
  %scaled = call %kir.d @kir.dec.mulk(%kir.d %a, i32 %upk)
  %uv = extractvalue %kir.d %scaled, 0
  %ub = extractvalue %kir.d %scaled, 2
  br label %join
join:
  %rv = phi i128 [ %dvz, %down ], [ %uv, %notdown ]
  %rb = phi i32 [ %dw, %down ], [ %ub, %notdown ]
  %low = trunc i128 %rv to i64
  %back = sext i64 %low to i128
  %fits = icmp eq i128 %back, %rv
  %nofit = xor i1 %fits, true
  %nw = zext i1 %nofit to i32
  %b1 = or i32 %bad, %rb
  %b2 = or i32 %b1, %nw
  %r2 = call %kir.d @kir.dec.make(i128 %rv, i32 8, i32 %b2)
  ret %kir.d %r2
}

; The value rounded to an integer (scale 0) by mode 0 trunc, 1 floor, 2 ceil or
; 3 half-even; bad when it does not fit i64 (or u64 when %unsigned is set).
define internal %kir.d @kir.dec.to_int(%kir.d %a, i32 %mode, i1 %unsigned) alwaysinline {
entry:
  %v = extractvalue %kir.d %a, 0
  %s = extractvalue %kir.d %a, 1
  %bad = extractvalue %kir.d %a, 2
  %atzero = icmp eq i32 %s, 0
  br i1 %atzero, label %whole, label %scaled
whole:
  br label %range
scaled:
  %big = icmp ugt i32 %s, 38
  %ss = select i1 %big, i32 0, i32 %s
  %den = call i128 @kir.dec.pow10(i32 %ss)
  %mag = call i128 @kir.dec.abs(i128 %v)
  %q0 = udiv i128 %mag, %den
  %r0 = urem i128 %mag, %den
  %q = select i1 %big, i128 0, i128 %q0
  %r = select i1 %big, i128 %mag, i128 %r0
  %neg = icmp slt i128 %v, 0
  %half = icmp eq i32 %mode, 3
  %rounded = call { i128, i1 } @kir.dec.rhe(i1 %neg, i128 %q, i128 %r, i128 %den)
  %hv0 = extractvalue { i128, i1 } %rounded, 0
  %hv = select i1 %big, i128 0, i128 %hv0
  %hfits = extractvalue { i128, i1 } %rounded, 1
  %hnofit0 = xor i1 %hfits, true
  %intable = xor i1 %big, true
  %hnofit = and i1 %hnofit0, %intable
  %rem = icmp ne i128 %r, 0
  %floor = icmp eq i32 %mode, 1
  %ceil = icmp eq i32 %mode, 2
  %nq = sub i128 0, %q
  %nq1 = sub i128 %nq, 1
  %pq1 = add i128 %q, 1
  %down = and i1 %floor, %rem
  %up = and i1 %ceil, %rem
  %nv0 = select i1 %down, i128 %nq1, i128 %nq
  %pv0 = select i1 %up, i128 %pq1, i128 %q
  %dv = select i1 %neg, i128 %nv0, i128 %pv0
  %sv = select i1 %half, i128 %hv, i128 %dv
  %sb0 = and i1 %half, %hnofit
  %sbw = zext i1 %sb0 to i32
  br label %range
range:
  %iv = phi i128 [ %v, %whole ], [ %sv, %scaled ]
  %ib = phi i32 [ %bad, %whole ], [ %sbw, %scaled ]
  %in_bad = or i32 %ib, %bad
  %lo = trunc i128 %iv to i64
  %slo = sext i64 %lo to i128
  %sfits = icmp eq i128 %slo, %iv
  %ulo = trunc i128 %iv to i64
  %uw = zext i64 %ulo to i128
  %ufits = icmp eq i128 %uw, %iv
  %fits = select i1 %unsigned, i1 %ufits, i1 %sfits
  %nofit = xor i1 %fits, true
  %nw = zext i1 %nofit to i32
  %fb = or i32 %in_bad, %nw
  %r2 = call %kir.d @kir.dec.make(i128 %iv, i32 0, i32 %fb)
  ret %kir.d %r2
}

; Square root at the operand scale. Construct the radicand in 256 bits;
; overflow there necessarily means the root is outside the signed carrier.
define internal %kir.d @kir.dec.sqrt(%kir.d %a) alwaysinline {
entry:
  %v = extractvalue %kir.d %a, 0
  %s = extractvalue %kir.d %a, 1
  %b = extractvalue %kir.d %a, 2
  %negative = icmp slt i128 %v, 0
  %isbad = icmp ne i32 %b, 0
  %invalid = or i1 %negative, %isbad
  br i1 %invalid, label %bad, label %zero.check
zero.check:
  %zero = icmp eq i128 %v, 0
  br i1 %zero, label %return.zero, label %scale.check
return.zero:
  ret %kir.d %a
scale.check:
  %large = icmp uge i32 %s, 77
  br i1 %large, label %bad, label %prepare
prepare:
  %initial = zext i128 %v to i256
  br label %scale.loop
scale.loop:
  %n = phi i256 [ %initial, %prepare ], [ %next, %scale.more ]
  %i = phi i32 [ 0, %prepare ], [ %i.next, %scale.more ]
  %scaled = icmp eq i32 %i, %s
  br i1 %scaled, label %search.start, label %scale.more
scale.more:
  ; (2^256-1)/10, checked before multiplying.
  %overflow = icmp ugt i256 %n, 11579208923731619542357098500868790785326998466564056403945758400791312963993
  %next = mul i256 %n, 10
  %i.next = add i32 %i, 1
  br i1 %overflow, label %bad, label %scale.loop
search.start:
  br label %search
search:
  %lo = phi i128 [ 0, %search.start ], [ %lo.next, %search.step ]
  %hi = phi i128 [ 170141183460469231731687303715884105727, %search.start ], [ %hi.next, %search.step ]
  %done = icmp eq i128 %lo, %hi
  br i1 %done, label %round, label %search.step
search.step:
  %delta = sub i128 %hi, %lo
  %half = lshr i128 %delta, 1
  %odd = and i128 %delta, 1
  %up = add i128 %half, %odd
  %mid = add i128 %lo, %up
  %wide = zext i128 %mid to i256
  %square = mul i256 %wide, %wide
  %fits = icmp ule i256 %square, %n
  %below = sub i128 %mid, 1
  %lo.next = select i1 %fits, i128 %mid, i128 %lo
  %hi.next = select i1 %fits, i128 %hi, i128 %below
  br label %search
round:
  %root = zext i128 %lo to i256
  %square.final = mul i256 %root, %root
  %threshold = add i256 %square.final, %root
  %round.up = icmp ugt i256 %n, %threshold
  %max = icmp eq i128 %lo, 170141183460469231731687303715884105727
  %round.overflow = and i1 %round.up, %max
  br i1 %round.overflow, label %bad, label %result
result:
  %increment = zext i1 %round.up to i128
  %rounded = add i128 %lo, %increment
  %out = call %kir.d @kir.dec.make(i128 %rounded, i32 %s, i32 0)
  ret %kir.d %out
bad:
  %failure = call %kir.d @kir.dec.make(i128 0, i32 %s, i32 1)
  ret %kir.d %failure
}
