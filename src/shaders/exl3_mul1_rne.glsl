// Deterministic binary32 -> binary16 round-to-nearest-even for the EXL3 mul1 decoder.
// Does not use packHalf2x16, whose rounding mode is implementation-defined.
uint exl3_f32_to_f16_rne_bits(float x)
{
  uint u = floatBitsToUint(x);
  uint sign = (u >> 16u) & 0x8000u;
  uint exp = (u >> 23u) & 0xffu;
  uint mant = u & 0x7fffffu;

  if (exp == 0xffu)
  {
    if (mant == 0u) return sign | 0x7c00u;
    uint payload = mant >> 13u;
    if (payload == 0u) payload = 1u;
    return sign | 0x7c00u | payload;
  }

  int e = int(exp) - 127;
  if (e > 15) return sign | 0x7c00u;

  if (e >= -14)
  {
    uint he = uint(e + 15);
    uint hm = mant >> 13u;
    uint rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u) != 0u))
    {
      ++hm;
      if (hm == 0x400u)
      {
        hm = 0u;
        ++he;
        if (he >= 31u) return sign | 0x7c00u;
      }
    }
    return sign | (he << 10u) | hm;
  }

  if (e < -25) return sign;
  uint sig = 0x800000u | mant;
  uint shift = uint(-e - 1);
  uint q = sig >> shift;
  uint remMask = (1u << shift) - 1u;
  uint rem = sig & remMask;
  uint halfway = 1u << (shift - 1u);
  if (rem > halfway || (rem == halfway && (q & 1u) != 0u)) ++q;
  return sign | q;
}

float exl3_f16_bits_to_f32(uint h)
{
  uint sign = (h & 0x8000u) << 16u;
  uint exp = (h >> 10u) & 0x1fu;
  uint mant = h & 0x03ffu;

  if (exp == 0u)
  {
    if (mant == 0u) return uintBitsToFloat(sign);
    int e = -14;
    while ((mant & 0x0400u) == 0u)
    {
      mant <<= 1u;
      --e;
    }
    mant &= 0x03ffu;
    return uintBitsToFloat(sign | (uint(e + 127) << 23u) | (mant << 13u));
  }
  if (exp == 0x1fu)
    return uintBitsToFloat(sign | 0x7f800000u | (mant << 13u));
  return uintBitsToFloat(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

// EXL3 mul1 codebook: half-FMA semantics, once-rounded to binary16 RNE.
float exl3_mul1_decode_rne(uint state)
{
  uint h = mul1_hash(state);
  uint byte_sum = (h & 0xffu) + ((h >> 8u) & 0xffu) +
                  ((h >> 16u) & 0xffu) + (h >> 24u);
  float v = unpackHalf2x16(0x6400u + byte_sum).x;
  precise float affine = fma(v, MUL1_K_INV, MUL1_K_BIAS);
  return exl3_f16_bits_to_f32(exl3_f32_to_f16_rne_bits(affine));
}



// Mul1 codebook states produce finite normal binary16 values; this specialized
// pair conversion keeps ties-to-even and carry into the exponent explicit.
uvec2 exl3_f32_to_f16_rne_normal_bits2(vec2 x)
{
  uvec2 u = floatBitsToUint(x);
  uvec2 sign = (u >> 16u) & 0x8000u;
  uvec2 exp32 = (u >> 23u) & 0xffu;
  uvec2 mant = u & 0x7fffffu;
  uvec2 exp16 = exp32 - 112u;
  uvec2 q = mant >> 13u;
  uvec2 rem = mant & 0x1fffu;
  uvec2 gt = uvec2(greaterThan(rem, uvec2(0x1000u)));
  uvec2 tieOdd = uvec2(equal(rem, uvec2(0x1000u))) & (q & 1u);
  uvec2 inc = gt | tieOdd;
  q += inc;
  exp16 += q >> 10u;
  q &= 0x03ffu;
  return sign | (exp16 << 10u) | q;
}

// Two-state variant: vectorizes hash, codebook input, fused affine operation,
// and exact integer narrowing while retaining the same RNE bit algorithm.
vec2 exl3_mul1_decode2_rne(uvec2 state)
{
  uvec2 h = state * 0x83DCD12Du;
  uvec2 sum = (h & 0xffu) + ((h >> 8u) & 0xffu) +
              ((h >> 16u) & 0xffu) + (h >> 24u);
  uint packedIn = (0x6400u + sum.x) | ((0x6400u + sum.y) << 16u);
  vec2 v = unpackHalf2x16(packedIn);
  precise vec2 affine = fma(v, vec2(MUL1_K_INV), vec2(MUL1_K_BIAS));
  uvec2 narrowed = exl3_f32_to_f16_rne_normal_bits2(affine);
  return unpackHalf2x16(narrowed.x | (narrowed.y << 16u));
}
