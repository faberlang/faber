{$mode objfpc}{$H+}{$Q+}{$B-}
program FaberProgram;
uses Math;
type FaberWide = record
  negative: Boolean;
  digit: array[0..4] of Int64;
end;
FaberWideOptional = record
  faber_some: Boolean;
  faber_val: FaberWide;
end;
{ Five base-10^9 digits, least significant first. The spare high bits
  allow one final range advance past a signed i128 sentinel. }
const FaberWideBase = Int64(1000000000);

function FaberWideFromText(const s: String): FaberWide;
var i, k: Integer;
    place: Int64;
begin
  FillChar(Result, SizeOf(Result), 0);
  Result.negative := s[1] = '-';
  k := 0;
  place := 1;
  for i := Length(s) downto 1 + Ord(Result.negative) do
  begin
    Result.digit[k] := Result.digit[k] + (Ord(s[i]) - Ord('0')) * place;
    place := place * 10;
    if place = FaberWideBase then
    begin
      place := 1;
      Inc(k);
    end;
  end;
end;

function FaberWideFromInt(v: Int64): FaberWide;
var i: Integer;
    part: Int64;
begin
  Result.negative := v < 0;
  for i := 0 to 4 do
  begin
    part := v mod FaberWideBase;
    if part < 0 then part := -part;
    Result.digit[i] := part;
    v := v div FaberWideBase;
  end;
end;

function FaberWideMagnitude(const a, b: FaberWide): Integer;
var i: Integer;
begin
  for i := 4 downto 0 do
  begin
    if a.digit[i] < b.digit[i] then Exit(-1);
    if a.digit[i] > b.digit[i] then Exit(1);
  end;
  Result := 0;
end;

function FaberWideCmp(const a, b: FaberWide): Integer;
begin
  if a.negative <> b.negative then
  begin
    if a.negative then Exit(-1);
    Exit(1);
  end;
  Result := FaberWideMagnitude(a, b);
  if a.negative then Result := -Result;
end;

procedure FaberWideFail;
begin
  WriteLn(StdErr, 'error: integer overflow');
  Halt(1);
end;

function FaberWideCheck(const a: FaberWide): FaberWide;
var limit: FaberWide;
begin
  if a.negative then
    limit := FaberWideFromText('-170141183460469231731687303715884105728')
  else
    limit := FaberWideFromText('170141183460469231731687303715884105727');
  if FaberWideMagnitude(a, limit) > 0 then FaberWideFail;
  Result := a;
end;

function FaberWideOpposite(const a: FaberWide): FaberWide;
begin
  Result := a;
  if FaberWideMagnitude(a, FaberWideFromInt(0)) <> 0 then
    Result.negative := not a.negative;
end;

function FaberWideAdvance(const a, b: FaberWide): FaberWide;
var i, order: Integer;
    carry, part: Int64;
begin
  carry := 0;
  Result.negative := a.negative;
  if a.negative = b.negative then
  begin
    for i := 0 to 4 do
    begin
      part := a.digit[i] + b.digit[i] + carry;
      carry := part div FaberWideBase;
      Result.digit[i] := part mod FaberWideBase;
    end;
    if carry <> 0 then FaberWideFail;
  end
  else
  begin
    order := FaberWideMagnitude(a, b);
    if order = 0 then Exit(FaberWideFromInt(0));
    if order < 0 then Result.negative := b.negative;
    for i := 0 to 4 do
    begin
      if order > 0 then part := a.digit[i] - b.digit[i] - carry
                   else part := b.digit[i] - a.digit[i] - carry;
      carry := 0;
      if part < 0 then
      begin
        part := part + FaberWideBase;
        carry := 1;
      end;
      Result.digit[i] := part;
    end;
  end;
end;

function FaberWideAdd(const a, b: FaberWide): FaberWide;
begin
  Result := FaberWideCheck(FaberWideAdvance(a, b));
end;

function FaberWideSub(const a, b: FaberWide): FaberWide;
begin
  Result := FaberWideCheck(FaberWideAdvance(a, FaberWideOpposite(b)));
end;

function FaberWideMul(const a, b: FaberWide): FaberWide;
var i, j: Integer;
    carry, part: Int64;
    digits: array[0..9] of Int64;
begin
  FillChar(digits, SizeOf(digits), 0);
  for i := 0 to 4 do
  begin
    carry := 0;
    for j := 0 to 4 do
    begin
      { At most (base-1)^2 + 2*(base-1), well inside Int64. }
      part := digits[i+j] + a.digit[i] * b.digit[j] + carry;
      digits[i+j] := part mod FaberWideBase;
      carry := part div FaberWideBase;
    end;
    digits[i+5] := carry;
  end;
  for i := 5 to 9 do
    if digits[i] <> 0 then FaberWideFail;
  for i := 0 to 4 do Result.digit[i] := digits[i];
  Result.negative := False;
  if FaberWideMagnitude(Result, FaberWideFromInt(0)) <> 0 then
    Result.negative := a.negative <> b.negative;
  Result := FaberWideCheck(Result);
end;

function FaberWideFit(const a: FaberWide; lo, hi: Int64): Int64;
var i: Integer;
begin
  if (FaberWideCmp(a, FaberWideFromInt(lo)) < 0) or
     (FaberWideCmp(a, FaberWideFromInt(hi)) > 0) then FaberWideFail;
  Result := 0;
  for i := 4 downto 0 do
    if a.negative then Result := Result * FaberWideBase - a.digit[i]
                  else Result := Result * FaberWideBase + a.digit[i];
end;

function FaberWideText(const a: FaberWide): String;
var i: Integer;
    part: String;
begin
  i := 4;
  while (i > 0) and (a.digit[i] = 0) do Dec(i);
  Str(a.digit[i], Result);
  while i > 0 do
  begin
    Dec(i);
    Str(a.digit[i], part);
    Result := Result + StringOfChar('0', 9 - Length(part)) + part;
  end;
  if a.negative then Result := '-' + Result;
end;// Faber integer / floors toward negative infinity; Pascal div truncates.
function FaberDiv(a, b: Int64): Int64;
begin
  Result := a div b;
  if ((a mod b) <> 0) and ((a < 0) <> (b < 0)) then
    Result := Result - 1;
end;// Faber integer % takes the divisor's sign; Pascal mod takes the dividend's.
function FaberMod(a, b: Int64): Int64;
begin
  Result := a mod b;
  if (Result <> 0) and ((Result < 0) <> (b < 0)) then
    Result := Result + b;
end;// Faber float text: the shortest digits that read back as the same double, in
// fixed notation with at least one decimal; a whole double of 2^52 or more
// prints its exact integer value. Exact big-number arithmetic throughout, so
// no digit depends on the library's rounding.
function FaberFloat(x: Double): String;
type
  TBig = record
    n: Integer;
    d: array[0..47] of Int64;
  end;
var
  bits: QWord absolute x;
  mant: Int64;
  expo, e, k, i, j, upto: Integer;
  t: Double;
  lowOk, tc1, tc2: Boolean;
  r, s, mp, mm, tmp: TBig;
  digits: String;
  q: Int64;

  procedure BigInt(var a: TBig; v: Int64);
  begin
    a.n := 0;
    while v > 0 do
    begin
      a.d[a.n] := v mod 1000000000;
      v := v div 1000000000;
      Inc(a.n);
    end;
  end;

  procedure BigMul(var a: TBig; m: Int64);
  var
    c, p: Int64;
    z: Integer;
  begin
    c := 0;
    for z := 0 to a.n - 1 do
    begin
      p := a.d[z] * m + c;
      a.d[z] := p mod 1000000000;
      c := p div 1000000000;
    end;
    while c > 0 do
    begin
      a.d[a.n] := c mod 1000000000;
      c := c div 1000000000;
      Inc(a.n);
    end;
  end;

  procedure BigPow(var a: TBig; base: Int64; times: Integer);
  var
    z: Int64;
    w: Integer;
  begin
    // base is 2 or 10; chunks of 2^29 and 10^9 keep each product below 2^63.
    while times > 0 do
    begin
      if base = 2 then
      begin
        w := times;
        if w > 29 then w := 29;
        z := Int64(1) shl w;
      end
      else
      begin
        w := times;
        if w > 9 then w := 9;
        z := 1;
        while w > 0 do
        begin
          z := z * 10;
          Dec(w);
        end;
        w := times;
        if w > 9 then w := 9;
      end;
      Dec(times, w);
      BigMul(a, z);
    end;
  end;

  procedure BigAdd(var a: TBig; const b: TBig);
  var
    z: Integer;
    c: Int64;
  begin
    c := 0;
    z := 0;
    while (z < a.n) or (z < b.n) or (c > 0) do
    begin
      if z >= a.n then
      begin
        a.d[z] := 0;
        a.n := z + 1;
      end;
      if z < b.n then c := c + b.d[z];
      c := c + a.d[z];
      a.d[z] := c mod 1000000000;
      c := c div 1000000000;
      Inc(z);
    end;
  end;

  procedure BigSub(var a: TBig; const b: TBig);
  var
    z: Integer;
    c: Int64;
  begin
    c := 0;
    for z := 0 to a.n - 1 do
    begin
      c := a.d[z] - c;
      if z < b.n then c := c - b.d[z];
      if c < 0 then
      begin
        a.d[z] := c + 1000000000;
        c := 1;
      end
      else
      begin
        a.d[z] := c;
        c := 0;
      end;
    end;
    while (a.n > 0) and (a.d[a.n - 1] = 0) do Dec(a.n);
  end;

  function BigCmp(const a, b: TBig): Integer;
  var
    z: Integer;
  begin
    Result := 0;
    if a.n <> b.n then
    begin
      if a.n > b.n then Result := 1 else Result := -1;
      Exit;
    end;
    for z := a.n - 1 downto 0 do
      if a.d[z] <> b.d[z] then
      begin
        if a.d[z] > b.d[z] then Result := 1 else Result := -1;
        Exit;
      end;
  end;

  function BigText(const a: TBig): String;
  var
    z: Integer;
    part: String;
  begin
    if a.n = 0 then
    begin
      Result := '0';
      Exit;
    end;
    Str(a.d[a.n - 1], Result);
    for z := a.n - 2 downto 0 do
    begin
      Str(a.d[z], part);
      Result := Result + StringOfChar('0', 9 - Length(part)) + part;
    end;
  end;

begin
  if x <> x then
  begin
    Result := 'NaN';
    Exit;
  end;
  if x > 1.7976931348623157e308 then
  begin
    Result := 'inf';
    Exit;
  end;
  if x < -1.7976931348623157e308 then
  begin
    Result := '-inf';
    Exit;
  end;
  Result := '';
  if (bits shr 63) <> 0 then Result := '-';
  expo := Integer((bits shr 52) and $7FF);
  mant := Int64(bits and $FFFFFFFFFFFFF);
  if expo = 0 then
    e := -1074
  else
  begin
    mant := mant + Int64($10000000000000);
    e := expo - 1075;
  end;
  if mant = 0 then
  begin
    Result := Result + '0.0';
    Exit;
  end;
  if e >= 0 then
  begin
    // 2^52 and up: a whole number, printed exactly.
    BigInt(r, mant);
    BigPow(r, 2, e);
    Result := Result + BigText(r) + '.0';
    Exit;
  end;
  // Shortest digits (Burger and Dybvig, free-format): r/s is the value scaled
  // so each step yields one digit; mp and mm are the half-gaps to the
  // neighbouring doubles, in the same scale.
  lowOk := (mant and 1) = 0;
  BigInt(r, mant * 2);
  BigInt(s, 1);
  BigPow(s, 2, 1 - e);
  BigInt(mp, 1);
  BigInt(mm, 1);
  if (expo > 1) and (mant = Int64($10000000000000)) then
  begin
    BigMul(r, 2);
    BigMul(s, 2);
    BigMul(mp, 2);
  end;
  t := Ln(Abs(x)) / 2.302585092994046 - 1e-10;
  k := Trunc(t);
  if (t > 0) and (t > k) then Inc(k);
  if k >= 0 then
    BigPow(s, 10, k)
  else
  begin
    BigPow(r, 10, -k);
    BigPow(mp, 10, -k);
    BigPow(mm, 10, -k);
  end;
  tmp := r;
  BigAdd(tmp, mp);
  i := BigCmp(tmp, s);
  if (i > 0) or (lowOk and (i = 0)) then
    Inc(k)
  else
  begin
    BigMul(r, 10);
    BigMul(mp, 10);
    BigMul(mm, 10);
  end;
  digits := '';
  repeat
    q := 0;
    while BigCmp(r, s) >= 0 do
    begin
      BigSub(r, s);
      Inc(q);
    end;
    i := BigCmp(r, mm);
    tc1 := (i < 0) or (lowOk and (i = 0));
    tmp := r;
    BigAdd(tmp, mp);
    i := BigCmp(tmp, s);
    tc2 := (i > 0) or (lowOk and (i = 0));
    if tc1 or tc2 then
    begin
      if tc1 and not tc2 then
        digits := digits + Chr(48 + q)
      else if tc2 and not tc1 then
        digits := digits + Chr(49 + q)
      else
      begin
        BigMul(r, 2);
        if BigCmp(r, s) < 0 then
          digits := digits + Chr(48 + q)
        else
          digits := digits + Chr(49 + q);
      end;
      Break;
    end;
    digits := digits + Chr(48 + q);
    BigMul(r, 10);
    BigMul(mp, 10);
    BigMul(mm, 10);
  until False;
  upto := Length(digits);
  if k <= 0 then
    Result := Result + '0.' + StringOfChar('0', -k) + digits
  else if k >= upto then
    Result := Result + digits + StringOfChar('0', k - upto) + '.0'
  else
    Result := Result + Copy(digits, 1, k) + '.' + Copy(digits, k + 1, upto - k);
end;
function sum_to(p_n: Int64): Int64;
var
  l_total: Int64;
  l_i: Int64;
  cursor: FaberWide;
  sentinel: FaberWide;
  stride: FaberWide;
  ascending: Boolean;
  first: Boolean;
begin
    l_total := 0;
    cursor := FaberWideFromInt(1);
    sentinel := FaberWideAdd(FaberWideFromInt(p_n), FaberWideFromInt(1));
    stride := FaberWideFromInt(1);
    if FaberWideCmp(stride, FaberWideFromInt(0)) <= 0 then
    begin
      WriteLn(StdErr, 'error: range step must be positive');
      Halt(1);
    end;
    ascending := True;
    if not ascending then stride := FaberWideOpposite(stride);
    first := True;
    while True do
    begin
        if not first then cursor := FaberWideAdvance(cursor, stride);
        first := False;
        if (ascending and (FaberWideCmp(cursor, sentinel) >= 0)) or
           (not ascending and (FaberWideCmp(cursor, sentinel) < 0)) then Break;
        l_i := FaberWideFit(cursor, Low(Int64), High(Int64));
        l_total := l_total + l_i;
    end;
    Result := l_total;
end;

function factorial(p_n: Int64): Int64;
begin
    if p_n <= 1 then
    begin
        Exit(1);
    end;
    Result := p_n * factorial(p_n - 1);
end;

function half(p_n: Int64): Int64;
begin
    Result := FaberDiv(p_n, 2);
end;

begin
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
    WriteLn('sums and factorials');
    WriteLn(sum_to(10));
    WriteLn(factorial(10));
    WriteLn(half(0 - 7));
    WriteLn(FaberFloat(7 / 2));
    WriteLn(FaberMod(half(7), 2));
    WriteLn(FaberFloat(1.5 + 2.0));
end.
