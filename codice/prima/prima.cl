__constant uint IV[8] = {
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
};

__constant int MSG_PERMUTATION[16] = {
    2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8
};

// Funzione di permutazione da chiamare all'inizio di ogni round
void apply_permutation(uint m[16]) {
    uint prev[16];
    for(int i = 0; i < 16; i++) prev[i] = m[i];
    for(int i = 0; i < 16; i++) m[i] = prev[MSG_PERMUTATION[i]];
}

void g_device(uint *v, int a, int b, int c, int d, uint mx, uint my) {
    v[a] = v[a] + v[b] + mx;
    // NB: la funzione rotate fa una rotazione a sinistra
    v[d] = rotate(v[d] ^ v[a], 16u); // 32 - 16
    v[c] = v[c] + v[d];
    v[b] = rotate(v[b] ^ v[c], 20u); // 32 - 12
    v[a] = v[a] + v[b] + my;
    v[d] = rotate(v[d] ^ v[a], 24u); // 32 - 8
    v[c] = v[c] + v[d];
    v[b] = rotate(v[b] ^ v[c], 25u); // 32 - 7
}

// total_bytes = dimensione totale del file
kernel void compress_chunks(global const uchar *input, global uint *output_cvs, uint n_chunks, uint total_bytes) {
    // Indice globale del work item
    uint gid = get_global_id(0); 
    if (gid >= n_chunks) return;

    // Calcolo inizio e dimensione del chunk
    uint chunk_start = gid * 1024;
    uint chunk_dim = (chunk_start + 1024 > total_bytes) ? (total_bytes - chunk_start) : 1024;

    // Calcolo del numero di blocchi
    uint n_blocks = (chunk_dim + 63) / 64;
    if (n_blocks == 0) n_blocks = 1; 

    // Inizializzazione del CV
    uint cv[8];
    for (int i = 0; i < 8; i++) cv[i] = IV[i]; 

    // Calcolo dell'hash di un chunk, un blocco alla volta
    for (int block_idx = 0; block_idx < n_blocks; block_idx++) {
        uint m[16] = {0}; 

        // Calcolo inizio e dimensione del blocco
        uint block_start = chunk_start + block_idx * 64;
        uint block_dim = (block_idx == n_blocks - 1) ? (chunk_dim - block_idx * 64) : 64;

        // Inizializzazione del messaggio
        for (uint i = 0; i < block_dim; i++) {
            uint word_idx = i >> 2;
            uint byte_shift = (i & 3) << 3;
            m[word_idx] |= ((uint)input[block_start + i]) << byte_shift;
        }

        // Impostazione dei flag
        uint flags = 0;
        if (block_idx == 0) flags |= 1;             // CHUNK_START
        if (block_idx == n_blocks - 1) flags |= 2;  // CHUNK_END
        if (n_chunks == 1 && (block_idx == n_blocks - 1)) flags |= 8; // ROOT

        // Inizializzazione dello stato v
        uint v[16]; 
        for (int i = 0; i < 8; i++)  v[i] = cv[i];
        for (int i = 0; i < 4; i++)  v[8+i] = IV[i];

        // contatore = indice del chunk = gid
        v[12] = (uint)(gid & 0xFFFFFFFF); // ultimi 32 bit
        v[13] = (uint)((ulong)gid >> 32); // primi 32 bit
        v[14] = block_dim;  
        v[15] = flags;

        // Esecuzione dei 7 round di permutazione
        for (int round = 0; round < 7; round++) {
            if (round > 0) {
                apply_permutation(m);
            }

            g_device(v, 0, 4, 8,  12, m[0], m[1]);
            g_device(v, 1, 5, 9,  13, m[2], m[3]);
            g_device(v, 2, 6, 10, 14, m[4], m[5]);
            g_device(v, 3, 7, 11, 15, m[6], m[7]);
            
            g_device(v, 0, 5, 10, 15, m[8],  m[9]);
            g_device(v, 1, 6, 11, 12, m[10], m[11]);
            g_device(v, 2, 7, 8,  13, m[12], m[13]);
            g_device(v, 3, 4, 9,  14, m[14], m[15]);
        }

        // XOR tra metà superiore e inferiore dello stato v
        for (int i = 0; i < 8; i++) {
            cv[i] = v[i] ^ v[i+8];
        }
    }

    // Scrittura del CV finale in global memory
    for (int i = 0; i < 8; i++) {
        output_cvs[gid * 8 + i] = cv[i];
    }
}