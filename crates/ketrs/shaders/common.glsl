// Shared declarations for ketrs's statevector compute shaders.
//
// Amplitudes are complex numbers (cplx: real, imaginary) of type `real`:
// doubles, or floats in the SINGLE = 1 variants for GPUs without 64-bit
// floats. Each shader
// processes `units` independent pieces of work (amplitude pairs, quads or
// single amplitudes) in a grid-stride loop, so any state size fits in the
// workgroup-count limit. Gate parameters (matrix entries, cosines, …) live in
// a separate buffer of doubles at `offset`.
//
// Shaders are built in two variants. With CHUNKED = 0 the state is one
// buffer. With CHUNKED = 1 it is split over up to MAX_CHUNKS buffers of
// 2^chunk_bits amplitudes each, indexed by the top bits of the amplitude
// index, for states larger than one buffer can hold. Shaders access
// amplitudes only through load_amp and store_amp.
//
// Chunked shaders reach the buffers through their device addresses, listed
// at bindings 4 and 5, not through an array of descriptors: NVIDIA's
// compiler turns a non-uniformly indexed descriptor array into a loop over
// the distinct indices, which ran 28-qubit circuits 10-20x slower on an
// RTX 4090.

#if CHUNKED
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#endif

#if SINGLE
#define real float
#define cplx vec2
#else
#define real double
#define cplx dvec2
#endif

layout(local_size_x = 256) in;

#define MAX_CHUNKS 16

// Binding 3 is a second state of the same size, the "partner", for kernels
// that combine two states (overlaps, H|ψ⟩); otherwise it repeats binding 0.
// Chunked kernels find the two states' chunks at bindings 4 and 5 instead.
#if CHUNKED
#if SINGLE
layout(buffer_reference, std430, buffer_reference_align = 8) buffer Chunk { cplx data[]; };
#else
layout(buffer_reference, std430, buffer_reference_align = 16) buffer Chunk { cplx data[]; };
#endif
layout(std430, set = 0, binding = 4) readonly buffer Chunks { uvec2 chunks[MAX_CHUNKS]; };
layout(std430, set = 0, binding = 5) readonly buffer PartnerChunks { uvec2 partner_chunks[MAX_CHUNKS]; };
#else
layout(std430, set = 0, binding = 0) buffer State { cplx amps[]; };
layout(std430, set = 0, binding = 3) buffer Partner { cplx partner_amps[]; };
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

// Generic slots; each shader documents its use of a, b, c.
layout(push_constant) uniform Push {
    uint a;
    uint b;
    uint c;
    uint units;
    uint offset;
    uint chunk_bits;
} pc;

#if CHUNKED
cplx load_amp(uint i) {
    return Chunk(chunks[i >> pc.chunk_bits]).data[i & ((1u << pc.chunk_bits) - 1u)];
}
void store_amp(uint i, cplx v) {
    Chunk(chunks[i >> pc.chunk_bits]).data[i & ((1u << pc.chunk_bits) - 1u)] = v;
}
cplx load_partner(uint i) {
    return Chunk(partner_chunks[i >> pc.chunk_bits]).data[i & ((1u << pc.chunk_bits) - 1u)];
}
void store_partner(uint i, cplx v) {
    Chunk(partner_chunks[i >> pc.chunk_bits]).data[i & ((1u << pc.chunk_bits) - 1u)] = v;
}
#else
cplx load_amp(uint i) {
    return amps[i];
}
void store_amp(uint i, cplx v) {
    amps[i] = v;
}
cplx load_partner(uint i) {
    return partner_amps[i];
}
void store_partner(uint i, cplx v) {
    partner_amps[i] = v;
}
#endif

cplx cmul(cplx x, cplx y) {
    return cplx(x.x * y.x - x.y * y.y, x.x * y.y + x.y * y.x);
}

// Complex parameter number i.
cplx cparam(uint i) {
    return cplx(param(pc.offset + 2u * i), param(pc.offset + 2u * i + 1u));
}

// k with a zero bit inserted at position `bit`.
uint insert_zero_bit(uint k, uint bit) {
    return ((k >> bit) << (bit + 1u)) | (k & ((1u << bit) - 1u));
}

// k with a zero bit inserted at each set bit of `mask`, lowest first.
uint insert_zero_bits(uint k, uint mask) {
    while (mask != 0u) {
        k = insert_zero_bit(k, uint(findLSB(mask)));
        mask &= mask - 1u;
    }
    return k;
}

uint parity(uint x) {
    return uint(bitCount(x)) & 1u;
}

#define FOR_EACH_UNIT(k) \
    for (uint k = gl_GlobalInvocationID.x; k < pc.units; k += gl_NumWorkGroups.x * 256u)
