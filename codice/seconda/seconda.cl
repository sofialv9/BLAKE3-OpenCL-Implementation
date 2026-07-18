__constant uint8 IV = (uint8)(
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
);

__constant uint16 MSG_PERMUTATION = (uint16)(2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8);

void apply_permutation(uint m[16]) {
    uint prev[16];
    for(int i = 0; i < 16; i++) prev[i] = m[i];
    for(int i = 0; i < 16; i++) m[i] = prev[MSG_PERMUTATION[i]];
}

// Funzione G vettorizzata
void g_device(uint4 *v0, uint4 *v1, uint4 *v2, uint4 *v3, uint4 mx, uint4 my) {
    *v0 = *v0 + *v1 + mx;
    *v3 = rotate(*v3 ^ *v0, 16u);
    *v2 = *v2 + *v3;
    *v1 = rotate(*v1 ^ *v2, 20u);
    *v0 = *v0 + *v1 + my;
    *v3 = rotate(*v3 ^ *v0, 24u);
    *v2 = *v2 + *v3;
    *v1 = rotate(*v1 ^ *v2, 25u);
}

// Kernel di compressione con vettorizzazione (uint4)
kernel void compress_chunks(global const uchar *input, global uint4 *output_cvs, uint n_chunks, uint total_bytes) {
    uint gid = get_global_id(0);
    if (gid >= n_chunks) return;

    uint chunk_start = gid * 1024;
    uint chunk_bytes = (chunk_start + 1024 > total_bytes) ? (total_bytes - chunk_start) : 1024;
    uint n_blocks = (chunk_bytes + 63) / 64;
    if (n_blocks == 0) n_blocks = 1;

    // CV vettorizzato
    uint4 cv0 = IV.s0123;
    uint4 cv1 = IV.s4567;

    for (int block_idx = 0; block_idx < n_blocks; block_idx++) {
        uint m[16] = {0}; 
        uint block_dim = (block_idx == n_blocks - 1) ? (chunk_bytes - block_idx * 64) : 64;
        uint block_start = chunk_start + block_idx * 64;

        for (uint i = 0; i < block_dim; i++) {
            uint word_idx = i >> 2;
            uint byte_shift = (i & 3) << 3;
            m[word_idx] |= ((uint)input[block_start + i]) << byte_shift;
        }

        uint flags = 0;
        if (block_idx == 0) flags |= 1;           
        if (block_idx == n_blocks - 1) flags |= 2;  
        if (n_chunks == 1 && (block_idx == n_blocks - 1)) flags |= 8; 

        // Stato v vettorizzato
        uint4 v0 = cv0;
        uint4 v1 = cv1;
        uint4 v2 = IV.s0123;
        uint4 v3 = (uint4)((uint)(gid & 0xFFFFFFFF), (uint)((ulong)gid >> 32), block_dim, flags);

        #pragma unroll
        for (int round = 0; round < 7; round++) {
            // Vettorizzazione della prima parte messaggio
            uint4 mx_col = (uint4)(m[0], m[2], m[4], m[6]);
            uint4 my_col = (uint4)(m[1], m[3], m[5], m[7]);
            g_device(&v0, &v1, &v2, &v3, mx_col, my_col);

            // Creazione dei vettori corrispondenti alle diagonali
            v1 = v1.yzwx; v2 = v2.zwxy; v3 = v3.wxyz;

            // Vettorizzazione della seconda parte del messaggio
            uint4 mx_diag = (uint4)(m[8], m[10], m[12], m[14]);
            uint4 my_diag = (uint4)(m[9], m[11], m[13], m[15]);
            g_device(&v0, &v1, &v2, &v3, mx_diag, my_diag);

            // Ripristino dell'ordine originale per il round successivo
            v1 = v1.wxyz; v2 = v2.zwxy; v3 = v3.yzwx; 

            if (round < 6) {
                apply_permutation(m);
            }
        }

        // Feed-forward vettorizzato
        cv0 = v0 ^ v2;
        cv1 = v1 ^ v3;
    }

    // Scrittura vettorizzata
    output_cvs[gid * 2] = cv0;
    output_cvs[gid * 2 + 1] = cv1;
}