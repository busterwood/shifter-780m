const uint blockBytes = format == 16u ? 66u : format == 22u ? 82u : 98u;

// Spread one sign nibble to four independent 0/1 bytes. Flipping the
// lower seven bits and adding one forms 128-mag in each negative lane.
// XOR the top bits last so even a zero magnitude cannot carry into its
// neighbour. IQ2/IQ3 codebook magnitudes fit in seven bits.
vec4 signed4(uint mag, uint nibble) {
    uint inc = ((nibble & 15u) * 0x00204081u) & 0x01010101u;
    uint top = inc << 7;
    uint packedBytes = ((mag ^ (top - inc)) + inc) ^ top;
    return vec4(ivec4(uvec4(packedBytes) << uvec4(24,16,8,0)) >> 24);
}

// The scale occupies the first half word of every 256-column block.
// All offsets after it are relative to the payload, which is only
// 2-byte aligned (including the 32-bit sign/scale fields).
void decode8(uint64_t block, uint lane, out vec4 lo, out vec4 hi, out float scale) {
    uint group = lane >> 2;
    uint sub = lane & 3u;
    uint64_t data = block + 2u;
    uint signs;
    uvec2 mag;
    float d = float(F16(block).v[0]);
    if (format == 22u) { // IQ2_S
        uint high = uint(U8(data).v[64u+group]);
        uint sc = uint(U8(data).v[72u+group]);
        uint index = uint(U8(data).v[lane]) | (((high >> (2u*sub)) & 3u) << 8);
        signs = uint(U8(data).v[32u+lane]);
        scale = d * (0.125 + 0.25*float((sc >> ((lane & 2u)*2u)) & 15u));
        mag = V2(p.grid).v[index];
    } else {
        uint word = format == 16u ? 4u*group+2u : 32u+2u*group;
        uint meta = uint(U16(data).v[word]) | (uint(U16(data).v[word+1]) << 16);
        uint bits = (meta >> (sub*7u)) & 127u;
        signs = bits | ((uint(bitCount(bits)) & 1u) << 7);
        if (format == 16u) { // IQ2_XXS
            mag = V2(p.grid).v[uint(U8(data).v[group*8u+sub])];
            scale = d * (0.125 + 0.25*float(meta >> 28));
        } else { // IQ3_XXS has adjacent indices for two four-value codes.
            uint pair = uint(U16(data).v[lane]);
            mag.x = U32(p.grid).v[(pair & 255u)*2u];
            mag.y = U32(p.grid).v[(pair >> 8)*2u];
            scale = d * (0.25 + 0.5*float(meta >> 28));
        }
    }
    lo = signed4(mag.x,signs);
    hi = signed4(mag.y,signs >> 4);
}
