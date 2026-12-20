// FP8 weights and half activations. Products with LoRA use the FP16 shader.
shared uint sa[BM * SA / 4];
shared floate4m3_t sb[BN * SA];
#ifdef DYNAMIC
shared float scales[BN / 16];
#endif

void stash(uint t, uvec4 wn[PER(WS)], XN xn[PER(XS)]) {
    [[unroll]] for (uint i = 0u; i < uint(PER(WS)); i++) {
        uint e = t + i * uint(THREADS);
#ifdef W8
        uint at = (e >> 2) * (SA / 4) + (e & 3u) * 2u;
        sa[at] = wn[i].x;
        sa[at+1] = wn[i].y;
#else
        uint at = (e >> 1) * (SA / 4) + (e & 1u) * 4u;
        for (uint j = 0; j < 4; j++) sa[at+j] = wn[i][j];
#endif
    }
    [[unroll]] for (uint i = 0u; i < uint(PER(XS)); i++) {
        uint e = t + i * uint(THREADS);
        uint at = (e >> 2) * SA + (e & 3u) * 8u;
        vec4 a0 = vec4(unpackHalf2x16(xn[i].x), unpackHalf2x16(xn[i].y));
        vec4 a1 = vec4(unpackHalf2x16(xn[i].z), unpackHalf2x16(xn[i].w));
#ifdef DYNAMIC
        // One wave covers 16 columns of 32 elements.
        vec4 v = max(abs(a0),abs(a1));
        float peak = subgroupMax(max(max(v.x,v.y),max(v.z,v.w)));
        float scale = max(peak, 1e-8) / 448.0;
        if (gl_SubgroupInvocationID == 0) scales[e/64] = scale;
        a0 /= scale;
        a1 /= scale;
#endif
        for (uint j = 0; j < 4; j++) {
            sb[at+j] = floate4m3_t(clamp(a0[j],-448.0,448.0));
            sb[at+4+j] = floate4m3_t(clamp(a1[j],-448.0,448.0));
        }
    }
}
