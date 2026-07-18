__constant uint8 IV = (uint8)(
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
);

// Maschere di permutazione per shuffle2 (i valori >= 8 pescano dal secondo vettore)
__constant uint8 MSG_PERMUTATION_TOP = (uint8)(2, 6, 3, 10, 7, 0, 4, 13);
__constant uint8 MSG_PERMUTATION_BOT = (uint8)(1, 11, 12, 5, 9, 14, 15, 8);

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

        global const uint8 *input_u8 = (global const uint8 *)(input + block_start);
        uint8 m_top = input_u8[0];
        uint8 m_bot = input_u8[1];

        uint flags = 0;
        if (block_idx == 0) flags |= 1;           
        if (block_idx == n_blocks - 1) flags |= 2;  
        if (n_chunks == 1 && (block_idx == n_blocks - 1)) flags |= 8; 

        uint8 v_top = (uint8)(cv0, cv1);
        uint8 v_bot = (uint8) (IV.s0123, (uint4)((uint)(gid & 0xFFFFFFFF), (uint)((ulong)gid >> 32), block_len, flags));

        #pragma unroll
        for (int round = 0; round < 7; round++) {
            // Estrazione parole per le colonne
            uint4 mx_col = m_top.s0246;
            uint4 my_col = m_top.s1357;
            uint4 v0 = v_top.s0123; uint4 v1 = v_top.s4567;
            uint4 v2 = v_bot.s0123; uint4 v3 = v_bot.s4567;
            g_vector(&v0, &v1, &v2, &v3, mx_col, my_col);

            // Swizzling dello stato per le diagonali
            v1 = v1.yzwx; v2 = v2.zwxy; v3 = v3.wxyz;

            // Estrazione parole per le diagonali
            uint4 mx_diag = m_bot.s0246;
            uint4 my_diag = m_bot.s1357;
            g_vector(&v0, &v1, &v2, &v3, mx_diag, my_diag);

            // Ripristino dello stato
            v1 = v1.wxyz; v2 = v2.zwxy; v3 = v3.yzwx;
            // Aggiornamento dello stato
            v_top = (uint8)(v0, v1);
            v_bot = (uint8)(v2, v3);

            if (round < 6) {
                uint8 next_top = shuffle2(m_top, m_bot, MSG_PERMUTATION_TOP);
                m_bot = shuffle2(m_top, m_bot, MSG_PERMUTATION_BOT);
                m_top = next_top;
            }
        }

        cv0 = v_top.s0123 ^ v_bot.s0123;
        cv1 = v_top.s4567 ^ v_bot.s4567;
    }

    output_cvs[gid] = (uint8)(cv0, cv1);
}