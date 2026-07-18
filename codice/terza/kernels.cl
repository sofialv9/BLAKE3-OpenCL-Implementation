__constant uint8 IV = (uint8)(
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
);

__constant uint16 MSG_PERMUTATION = (uint16)(2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8);
__constant uint16 DIAG_MASK = (uint16)(0, 1, 2, 3, 5, 6, 7, 4, 10, 11, 8, 9, 15, 12, 13, 14);
__constant uint16 COL_MASK  = (uint16)(0, 1, 2, 3, 7, 4, 5, 6, 10, 11, 8, 9, 13, 14, 15, 12);

void g_vector(uint4 *v0, uint4 *v1, uint4 *v2, uint4 *v3, uint4 mx, uint4 my) {
    *v0 = *v0 + *v1 + mx;
    *v3 = rotate(*v3 ^ *v0, 16u);
    *v2 = *v2 + *v3;
    *v1 = rotate(*v1 ^ *v2, 20u);
    *v0 = *v0 + *v1 + my;
    *v3 = rotate(*v3 ^ *v0, 24u);
    *v2 = *v2 + *v3;
    *v1 = rotate(*v1 ^ *v2, 25u);
}

// Kernel di compressione (vettorizzato uint16)
kernel void compress_chunks(global const uchar *input, global uint8 *output_cvs, uint n_chunks, uint total_bytes) {
    uint gid = get_global_id(0);
    if (gid >= n_chunks) return;

    uint chunk_start = gid * 1024;
    uint chunk_bytes = (chunk_start + 1024 > total_bytes) ? (total_bytes - chunk_start) : 1024;
    uint n_blocks = (chunk_bytes + 63) / 64;
    if (n_blocks == 0) n_blocks = 1;

    uint4 cv0 = IV.s0123;
    uint4 cv1 = IV.s4567;

    for (int block_idx = 0; block_idx < n_blocks; block_idx++) {
        uint block_len = (block_idx == n_blocks - 1) ? (chunk_bytes - block_idx * 64) : 64;
        uint block_start = chunk_start + block_idx * 64;
        uint16 m = ((global const uint16 *)(input + block_start))[0];

        uint flags = 0;
        if (block_idx == 0) flags |= 1;
        if (block_idx == n_blocks - 1) flags |= 2;
        if (n_chunks == 1 && (block_idx == n_blocks - 1)) flags |= 8;

        uint16 v = (uint16)(cv0, cv1, IV.s0123, (uint4)((uint)(gid & 0xFFFFFFFF), (uint)((ulong)gid >> 32), block_len, flags));

        #pragma unroll
        for (int round = 0; round < 7; round++) {
            uint4 v0 = v.s0123; uint4 v1 = v.s4567;
            uint4 v2 = v.s89ab; uint4 v3 = v.scdef;

            g_vector(&v0, &v1, &v2, &v3, m.s0246, m.s1357);
            v = shuffle((uint16)(v0, v1, v2, v3), DIAG_MASK);
            
            v0 = v.s0123; v1 = v.s4567; v2 = v.s89ab; v3 = v.scdef;

            g_vector(&v0, &v1, &v2, &v3, m.s8ace, m.s9bdf);
            v = shuffle((uint16)(v0, v1, v2, v3), COL_MASK);

            if (round < 6) m = shuffle(m, MSG_PERMUTATION);
        }

        cv0 = v.s0123 ^ v.s89ab;
        cv1 = v.s4567 ^ v.scdef;
    }
    
    output_cvs[gid] = (uint8)(cv0, cv1);
}

// Kernel di riduzione ad albero
kernel void reduce_level(global const uint8 *input, global uint8 *output, uint n_in_nodes, uint is_last_merge) {
    uint gid = get_global_id(0);
    uint n_out_nodes = (n_in_nodes + 1) / 2;
    if (gid >= n_out_nodes) return;

    // Indici dei nodi figli (sinistro e destro)
    uint left_idx = gid * 2;
    uint right_idx = left_idx + 1;

    // Nodo spaiato -> promosso immediatamente al livello superiore
    if (right_idx == n_in_nodes) { 
        output[gid] = input[left_idx];
        return;
    }

    uint8 left  = input[left_idx];
    uint8 right = input[right_idx];
    
    uint16 m = (uint16)(left, right);
    uint flags = is_last_merge ? (4 | 8) : 4;

    uint16 v = (uint16)(IV.s0123, IV.s4567, IV.s0123, (uint4)(0u, 0u, 64u, flags));

    #pragma unroll
    for (int round = 0; round < 7; round++) {
        uint4 v0 = v.s0123; uint4 v1 = v.s4567;
        uint4 v2 = v.s89ab; uint4 v3 = v.scdef;
        g_vector(&v0, &v1, &v2, &v3, m.s0246, m.s1357);
        v = shuffle((uint16)(v0, v1, v2, v3), DIAG_MASK);
        
        v0 = v.s0123; v1 = v.s4567; v2 = v.s89ab; v3 = v.scdef;
        g_vector(&v0, &v1, &v2, &v3, m.s8ace, m.s9bdf);
        v = shuffle((uint16)(v0, v1, v2, v3), COL_MASK);

        if (round < 6) m = shuffle(m, MSG_PERMUTATION);
    }

    output[gid] = (uint8)(v.s0123 ^ v.s89ab, v.s4567 ^ v.scdef);
}