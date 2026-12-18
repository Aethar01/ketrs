// Shared declarations for ketrs's statevector compute shaders.
//
// Amplitudes are `amp_t`:
// - REAL = 0: complex numbers (`cplx`: `dvec2` in DOUBLE, `vec2` in SINGLE)
// - REAL = 1: real scalars (`real`: `double` in DOUBLE, `float` in SINGLE)
//
// Shaders are built in CHUNKED = 0 and CHUNKED = 1 variants:
// - CHUNKED = 0: single storage buffer, pure 32-bit `uint` indexing.
// - CHUNKED = 1: arbitrary number of buffers of 2^chunk_bits amplitudes each
//   (no MAX_CHUNKS cap, runtime-sized SSBO), addressed via 64-bit `uvec2`
//   indices and buffer device addresses so qubit count is bounded only by VRAM.
//
// Shaders access amplitudes only through load_amp / store_amp / load_partner /
// store_partner.

#if CHUNKED
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#endif

#ifndef REAL
#define REAL 0
#endif

#if SINGLE
#define real float
#define cplx vec2
#else
#define real double
#define cplx dvec2
#endif

#if REAL
#define amp_t real
#define AMP_ZERO real(0.0)
#define AMP_WORDS 1u
#else
#define amp_t cplx
#define AMP_ZERO cplx(0.0)
#define AMP_WORDS 2u
#endif

layout(local_size_x = 256) in;

// Binding 3 is a second state of the same size, the "partner", for kernels
// that combine two states (overlaps, H|ψ⟩); otherwise it repeats binding 0.
// Chunked kernels find the two states' chunks at bindings 4 and 5 instead.
#if CHUNKED
#if REAL
#if SINGLE
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Chunk { real data[]; };
#else
layout(buffer_reference, std430, buffer_reference_align = 8) buffer Chunk { real data[]; };
#endif
#else
#if SINGLE
layout(buffer_reference, std430, buffer_reference_align = 8) buffer Chunk { cplx data[]; };
#else
layout(buffer_reference, std430, buffer_reference_align = 16) buffer Chunk { cplx data[]; };
#endif
#endif
layout(std430, set = 0, binding = 4) readonly buffer Chunks { uvec2 chunks[]; };
layout(std430, set = 0, binding = 5) readonly buffer PartnerChunks { uvec2 partner_chunks[]; };
#else
layout(std430, set = 0, binding = 0) buffer State { amp_t amps[]; };
layout(std430, set = 0, binding = 3) buffer Partner { amp_t partner_amps[]; };
#endif

// Parameters use native 32-bit words in SINGLE = 1 (u32 for integers/masks and
// floatBitsToUint for floats) and 64-bit doubles in SINGLE = 0.
#if SINGLE
layout(std430, set = 0, binding = 1) readonly buffer Params { uint params_raw[]; };

real param(uint i) {
    return uintBitsToFloat(params_raw[i]);
}

uint param_uint(uint i) {
    return params_raw[i];
}
#else
layout(std430, set = 0, binding = 1) readonly buffer Params { double params[]; };

real param(uint i) {
    return params[i];
}

uint param_uint(uint i) {
    return uint(params[i]);
}
#endif

// 48-byte push constants shared across all statevector kernels.
// a, b, c, units are 64-bit (lo = .x, hi = .y); CHUNKED = 0 uses only .x.
layout(push_constant) uniform Push {
    uvec2 a;
    uvec2 b;
    uvec2 c;
    uvec2 units;
    uint offset;
    uint chunk_bits;
    uint n_qubits;
    uint _pad;
} pc;

cplx cmul(cplx x, cplx y) {
    return cplx(x.x * y.x - x.y * y.y, x.x * y.y + x.y * y.x);
}

cplx cparam(uint i) {
    return cplx(param(pc.offset + 2u * i), param(pc.offset + 2u * i + 1u));
}

#if REAL
real amp_norm_sqr(real a) {
    return a * a;
}
real amp_mul(real x, real y) {
    return x * y;
}
real amp_conj_mul(real x, real y) {
    return x * y;
}
real amp_dot_re(real x, real y) {
    return x * y;
}
real amp_at(uint p) {
    return param(p);
}
real aparam(uint i) {
    return param(pc.offset + i);
}
#else
real amp_norm_sqr(cplx a) {
    return a.x * a.x + a.y * a.y;
}
cplx amp_mul(cplx x, cplx y) {
    return cmul(x, y);
}
cplx amp_conj_mul(cplx x, cplx y) {
    return cmul(cplx(x.x, -x.y), y);
}
real amp_dot_re(cplx x, cplx y) {
    return x.x * y.x + x.y * y.y;
}
cplx amp_at(uint p) {
    return cplx(param(p), param(p + 1u));
}
cplx aparam(uint i) {
    return cparam(i);
}
#endif

uint parity(uint x) {
    return uint(bitCount(x)) & 1u;
}

uint insert_zero_bit_u32(uint k, uint bit) {
    uint hi = (bit < 31u) ? ((k >> bit) << (bit + 1u)) : 0u;
    return hi | (k & ((1u << bit) - 1u));
}

uint insert_zero_bits_u32(uint k, uint mask) {
    while (mask != 0u) {
        k = insert_zero_bit_u32(k, uint(findLSB(mask)));
        mask &= mask - 1u;
    }
    return k;
}

#if CHUNKED
#define idx_t uvec2
#define IDX_ZERO uvec2(0u, 0u)
#define IDX_FROM_U32(v) uvec2((v), 0u)
#define IDX_PC(field) (field)
#define IDX_IS_ZERO(v) (((v).x | (v).y) == 0u)
#define IDX_EQ(lhs, rhs) ((lhs).x == (rhs).x && (lhs).y == (rhs).y)
#define IDX_BIT(bit) ((bit) < 32u ? uvec2(1u << (bit), 0u) : uvec2(0u, 1u << ((bit) - 32u)))
#define IDX_OR(lhs, rhs) ((lhs) | (rhs))
#define IDX_AND(lhs, rhs) ((lhs) & (rhs))
#define IDX_XOR(lhs, rhs) ((lhs) ^ (rhs))
#define IDX_NOT(v) (~(v))

uvec2 idx_all_mask(uint n) {
    if (n == 0u) return uvec2(0u, 0u);
    if (n < 32u) return uvec2((1u << n) - 1u, 0u);
    if (n == 32u) return uvec2(0xffffffffu, 0u);
    if (n < 64u) return uvec2(0xffffffffu, (1u << (n - 32u)) - 1u);
    return uvec2(0xffffffffu, 0xffffffffu);
}

bool idx_lt(uvec2 x, uvec2 y) {
    return x.y < y.y || (x.y == y.y && x.x < y.x);
}

uvec2 idx_add_u32(uvec2 x, uint b) {
    uint lo = x.x + b;
    uint carry = lo < x.x ? 1u : 0u;
    return uvec2(lo, x.y + carry);
}

uvec2 idx_shl(uvec2 x, uint s) {
    if (s == 0u) return x;
    if (s < 32u) return uvec2(x.x << s, (x.y << s) | (x.x >> (32u - s)));
    return uvec2(0u, x.x << (s - 32u));
}

bool idx_is_single_bit(uvec2 m) {
    bool lo_one = (m.x != 0u) && ((m.x & (m.x - 1u)) == 0u);
    bool hi_one = (m.y != 0u) && ((m.y & (m.y - 1u)) == 0u);
    return (lo_one && m.y == 0u) || (hi_one && m.x == 0u);
}

uint idx_lsb(uvec2 m) {
    return m.x != 0u ? uint(findLSB(m.x)) : (32u + uint(findLSB(m.y)));
}

uint idx_msb(uvec2 m) {
    return m.y != 0u ? (32u + uint(findMSB(m.y))) : uint(findMSB(m.x));
}

uvec2 insert_zero_bit(uvec2 k, uint bit) {
    if (bit == 0u) {
        return uvec2(k.x << 1u, (k.y << 1u) | (k.x >> 31u));
    } else if (bit < 32u) {
        uint low_mask = (1u << bit) - 1u;
        uint lo = ((k.x & ~low_mask) << 1u) | (k.x & low_mask);
        uint hi = (k.y << 1u) | (k.x >> 31u);
        return uvec2(lo, hi);
    } else if (bit == 32u) {
        return uvec2(k.x, k.y << 1u);
    } else {
        uint b = bit - 32u;
        uint low_mask = (1u << b) - 1u;
        uint hi = ((k.y & ~low_mask) << 1u) | (k.y & low_mask);
        return uvec2(k.x, hi);
    }
}

uvec2 insert_zero_bits(uvec2 k, uvec2 mask) {
    uint lo = mask.x;
    while (lo != 0u) {
        k = insert_zero_bit(k, uint(findLSB(lo)));
        lo &= lo - 1u;
    }
    uint hi = mask.y;
    while (hi != 0u) {
        k = insert_zero_bit(k, 32u + uint(findLSB(hi)));
        hi &= hi - 1u;
    }
    return k;
}

uint parity_idx(uvec2 x) {
    return uint(bitCount(x.x) + bitCount(x.y)) & 1u;
}

uvec2 deposit_idx(uvec2 src, uvec2 mask) {
    uvec2 out_bits = uvec2(0u, 0u);
    uint bit_idx = 0u;
    uint lo = mask.x;
    while (lo != 0u) {
        uint lowest = lo & (~lo + 1u);
        bool set = bit_idx < 32u
            ? ((src.x & (1u << bit_idx)) != 0u)
            : ((src.y & (1u << (bit_idx - 32u))) != 0u);
        if (set) {
            out_bits.x |= lowest;
        }
        lo &= lo - 1u;
        bit_idx++;
    }
    uint hi = mask.y;
    while (hi != 0u) {
        uint lowest = hi & (~hi + 1u);
        bool set = bit_idx < 32u
            ? ((src.x & (1u << bit_idx)) != 0u)
            : ((src.y & (1u << (bit_idx - 32u))) != 0u);
        if (set) {
            out_bits.y |= lowest;
        }
        hi &= hi - 1u;
        bit_idx++;
    }
    return out_bits;
}

uvec2 param_mask(uint p) {
    return uvec2(param_uint(p), param_uint(p + 1u));
}

uint chunk_of(uvec2 i) {
    return (pc.chunk_bits == 0u ? 0u : (i.y << (32u - pc.chunk_bits))) | (i.x >> pc.chunk_bits);
}

uint local_of(uvec2 i) {
    return i.x & ((1u << pc.chunk_bits) - 1u);
}

amp_t load_amp(uvec2 i) {
    return Chunk(chunks[chunk_of(i)]).data[local_of(i)];
}
void store_amp(uvec2 i, amp_t v) {
    Chunk(chunks[chunk_of(i)]).data[local_of(i)] = v;
}
amp_t load_partner(uvec2 i) {
    return Chunk(partner_chunks[chunk_of(i)]).data[local_of(i)];
}
void store_partner(uvec2 i, amp_t v) {
    Chunk(partner_chunks[chunk_of(i)]).data[local_of(i)] = v;
}

#define FOR_EACH_UNIT(k) \
    for (uvec2 k = uvec2(gl_GlobalInvocationID.x, 0u); idx_lt(k, pc.units); k = idx_add_u32(k, gl_NumWorkGroups.x * 256u))
#else
#define idx_t uint
#define IDX_ZERO 0u
#define IDX_FROM_U32(v) (v)
#define IDX_PC(field) ((field).x)
#define IDX_IS_ZERO(v) ((v) == 0u)
#define IDX_EQ(x, y) ((x) == (y))
#define IDX_BIT(bit) (1u << (bit))
#define IDX_OR(x, y) ((x) | (y))
#define IDX_AND(x, y) ((x) & (y))
#define IDX_XOR(x, y) ((x) ^ (y))
#define IDX_NOT(x) (~(x))

uint idx_all_mask(uint n) {
    return n >= 32u ? 0xffffffffu : (1u << n) - 1u;
}

bool idx_lt(uint x, uint y) {
    return x < y;
}

uint idx_add_u32(uint x, uint b) {
    return x + b;
}

uint idx_shl(uint x, uint s) {
    return x << s;
}

bool idx_is_single_bit(uint m) {
    return m != 0u && (m & (m - 1u)) == 0u;
}

uint idx_lsb(uint m) {
    return uint(findLSB(m));
}

uint idx_msb(uint m) {
    return uint(findMSB(m));
}

uint insert_zero_bit(uint k, uint bit) {
    return insert_zero_bit_u32(k, bit);
}

uint insert_zero_bits(uint k, uint mask) {
    return insert_zero_bits_u32(k, mask);
}

uint parity_idx(uint x) {
    return parity(x);
}

uint deposit_idx(uint src, uint mask) {
    uint out_bits = 0u;
    for (uint bit = 1u; mask != 0u; bit <<= 1u) {
        uint lowest = mask & (~mask + 1u);
        if ((src & bit) != 0u) {
            out_bits |= lowest;
        }
        mask &= mask - 1u;
    }
    return out_bits;
}

uint param_mask(uint p) {
    return param_uint(p);
}

amp_t load_amp(uint i) {
    return amps[i];
}
void store_amp(uint i, amp_t v) {
    amps[i] = v;
}
amp_t load_partner(uint i) {
    return partner_amps[i];
}
void store_partner(uint i, amp_t v) {
    partner_amps[i] = v;
}

#define FOR_EACH_UNIT(k) \
    for (uint k = gl_GlobalInvocationID.x; k < pc.units.x; k += gl_NumWorkGroups.x * 256u)
#endif

// Workgroup-wide sum reduction over 256 threads, using subgroup arithmetic
// when SUBGROUP=1 and a shared-memory tree otherwise. Declares shared scratch
// `BUF_NAME`, `TYPE FN_NAME(TYPE acc)`, and `bool is_workgroup_leader()` (only
// the thread where `is_workgroup_leader()` is true receives the final sum).
#if SUBGROUP
#define REDUCE_WORKGROUP(FN_NAME, BUF_NAME, TYPE, ZERO) \
    shared TYPE BUF_NAME[64]; \
    TYPE FN_NAME(TYPE acc) { \
        acc = subgroupAdd(acc); \
        if (gl_SubgroupInvocationID == 0u) { \
            BUF_NAME[gl_SubgroupID] = acc; \
        } \
        barrier(); \
        TYPE res = ZERO; \
        if (gl_SubgroupID == 0u) { \
            TYPE v = ZERO; \
            for (uint i = gl_SubgroupInvocationID; i < gl_NumSubgroups; i += gl_SubgroupSize) { \
                v += BUF_NAME[i]; \
            } \
            res = subgroupAdd(v); \
        } \
        return res; \
    } \
    bool is_workgroup_leader() { \
        return gl_SubgroupID == 0u && gl_SubgroupInvocationID == 0u; \
    }
#else
#define REDUCE_WORKGROUP(FN_NAME, BUF_NAME, TYPE, ZERO) \
    shared TYPE BUF_NAME[256]; \
    TYPE FN_NAME(TYPE acc) { \
        uint lane = gl_LocalInvocationID.x; \
        BUF_NAME[lane] = acc; \
        barrier(); \
        for (uint s = 128u; s > 0u; s >>= 1u) { \
            if (lane < s) { \
                BUF_NAME[lane] += BUF_NAME[lane + s]; \
            } \
            barrier(); \
        } \
        return BUF_NAME[0]; \
    } \
    bool is_workgroup_leader() { \
        return gl_LocalInvocationID.x == 0u; \
    }
#endif
