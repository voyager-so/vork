// Canvas placement adds an exact local binary32 to a binary64 world translation,
// rounds to binary64, then converts the model to binary32. Keep both roundings.
// Word pairs use (low, high); normalized significands have their leading bit
// at bit 55, leaving three low guard/round/sticky bits for binary64 addition.
fn shiftRightSticky(v: vec2u, n: u32) -> vec2u {
  if n == 0u { return v; }
  if n < 32u {
    return vec2u((v.x >> n) | (v.y << (32u-n)) | u32((v.x << (32u-n)) != 0u), v.y >> n);
  }
  if n == 32u { return vec2u(v.y | u32(v.x != 0u), 0u); }
  if n < 64u {
    return vec2u((v.y >> (n-32u)) | u32(v.x != 0u || (v.y << (64u-n)) != 0u), 0u);
  }
  return vec2u(u32(any(v != vec2u(0))), 0u);
}

fn pairAdd(a: vec2u, b: vec2u) -> vec2u {
  let lo = a.x + b.x;
  return vec2u(lo, a.y + b.y + u32(lo < a.x));
}

fn shiftedLeft(v: vec2u, n: u32) -> vec2u {
  if n == 0u { return v; }
  if n >= 32u { return vec2u(0u, v.x << (n-32u)); }
  return vec2u(v.x << n, (v.y << n) | (v.x >> (32u-n)));
}

fn roundedSignificand(v: vec2u) -> vec2u {
  let increment = u32((v.x & 7u) > 4u || (v.x & 15u) == 12u);
  return pairAdd(vec2u((v.x >> 3u) | (v.y << 29u), v.y >> 3u), vec2u(increment, 0u));
}

// 'words' encodes the exponent (biased by 2048, negative if signed) and
// 53 significand bits in three exactly representable base-2^24 digits.
fn orderedTranslation(localBits: u32, words: vec3f) -> f32 {
  let localExponent = (localBits >> 23u) & 255u;
  if words.z == 0.0 { return bitcast<f32>(select(localBits, 0u, (localBits << 1u) == 0u)); }
  // For an exactly binary32 parent, the sum of two normal binary32 inputs
  // rounds identically through binary64. Use the integer path for tiny sums.
  if words.z == 4096.0 && localExponent >= 27u {
    return words.x + bitcast<f32>(localBits);
  }
  var a: vec2u;
  var e: i32;
  var neg: bool;
  if words.z == 4096.0 {
    let bits = bitcast<u32>(words.x);
    let exp = (bits >> 23u) & 255u;
    let sig = (bits & 0x7fffffu) | select(0u, 0x800000u, exp != 0u);
    let shift = countLeadingZeros(sig) - 8u;
    a = vec2u(0u, sig << shift);
    e = i32(max(exp, 1u)) - 127 - i32(shift);
    neg = (bits >> 31u) != 0u;
  } else {
    let code = u32(abs(words.z));
    e = i32(code >> 5u) - 2048;
    neg = words.z < 0.;
    let low = u32(words.x);
    let middle = u32(words.y);
    a = shiftedLeft(vec2u(low | (middle << 24u), (middle >> 8u) | ((code & 31u) << 16u)), 3u);
  }
  var b = vec2u(0u);
  var be = -2048;
  let bneg = (localBits >> 31u) != 0u;
  let significand = (localBits & 0x7fffffu) | select(0u, 0x800000u, localExponent != 0u);
  if significand != 0u {
    let shift = countLeadingZeros(significand) - 8u;
    b = vec2u(0u, significand << shift);
    be = i32(max(localExponent,1u)) - 127 - i32(shift);
  }
  if be > e || (be == e && (b.y > a.y || (b.y == a.y && b.x > a.x))) {
    let tmp = a; a = b; b = tmp;
    let te = e; e = be; be = te;
    neg = bneg;
  }
  let aligned = shiftRightSticky(b, u32(e - be));
  var sum: vec2u;
  if (words.z < 0. || (words.z == 4096. && words.x < 0.)) == bneg {
    sum = pairAdd(a, aligned);
  } else {
    sum = vec2u(a.x - aligned.x, a.y - aligned.y - u32(a.x < aligned.x));
  }
  if all(sum == vec2u(0u)) { return 0.; }
  if sum.y >= 0x1000000u {
    sum = shiftRightSticky(sum, 1u); e += 1;
  } else {
    let zeros = select(32u + countLeadingZeros(sum.x), countLeadingZeros(sum.y), sum.y != 0u);
    sum = shiftedLeft(sum, zeros - 8u); e -= i32(zeros - 8u);
  }
  var wide = roundedSignificand(sum);
  if wide.y >= 0x200000u { wide = shiftRightSticky(wide, 1u); e += 1; }
  // 53 -> 24 significant bits (plus any subnormal shift), retaining GRS.
  let narrow = roundedSignificand(shiftRightSticky(wide, u32(26 + max(-126-e, 0)))).x;
  let sign = u32(neg) << 31u;
  let encoded = (u32(max(e + 126, 0)) << 23u) + narrow;
  if e > 127 || encoded >= 0x7f800000u { return bitcast<f32>(sign | 0x7f800000u); }
  return bitcast<f32>(sign | encoded);
}
