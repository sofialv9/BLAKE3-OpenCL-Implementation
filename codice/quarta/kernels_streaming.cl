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

// Kernel di compressione aggiornato per lo streaming
kernel void compress_chunks(global const uchar *in_buf, global uint8 *out_buf, uint n_chunks, ulong file_size, ulong section_offset, uint is_last_section, ulong chunk_offset) {
    uint gid = get_global_id(0);
    if (gid >= n_chunks) return; 

    // Calcolo dei byte totali rimasti nel file a partire da questa sezione
    ulong section_dim = file_size - (chunk_offset * 1024);

    // Calcolo locale alla sezione corrente per l'input buffer
    ulong chunk_start = (ulong)gid * 1024;
    ulong chunk_bytes = (chunk_start + 1024 > section_dim) ? (section_dim - chunk_start) : 1024;
    uint n_blocks = (chunk_bytes + 63) / 64;
    if (n_blocks == 0) n_blocks = 1;

    uint4 cv0 = IV.s0123;
    uint4 cv1 = IV.s4567;

    // Indice del chunk all'interno dell'intero file
    ulong chunk_idx = chunk_offset + gid;

    for (int block_idx = 0; block_idx < n_blocks; block_idx++) {
        uint block_len = (block_idx == n_blocks - 1) ? (chunk_bytes - block_idx * 64) : 64;
        ulong block_start = chunk_start + (ulong)block_idx * 64;
        
        uint16 m = ((global const uint16 *)(in_buf + block_start))[0];

        uint flags = 0;
        if (block_idx == 0) flags |= 1;
        if (block_idx == n_blocks - 1) flags |= 2;
        
        // Se l'intero file è composto da un solo chunk, il blocco finale è anche la ROOT dell'albero
        if (file_size <= 1024 && (block_idx == n_blocks - 1)) flags |= 8; 

        // Inizializzazione dello stato usando l'indice chunk
        uint16 v = (uint16)(cv0, cv1, IV.s0123, (uint4)((uint)(chunk_idx & 0xFFFFFFFF), (uint)(chunk_idx >> 32), block_len, flags));

        #pragma unroll
        for (int round = 0; round < 7; round++) {
            uint4 v0 = v.s0123; uint4 v1 = v.s4567; uint4 v2 = v.s89ab; uint4 v3 = v.scdef;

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
    
    // Scrittura nell'array globale usando l'indice assoluto
    out_buf[chunk_idx] = (uint8)(cv0, cv1);
}

// Kernel di riduzione ad albero
kernel void reduce_vectorized(global const uint8 *input, global uint8 *output, uint n_in_nodes, uint is_last_merge) {
    uint gid = get_global_id(0);
    uint n_out_nodes = (n_in_nodes + 1) / 2;
    if (gid >= n_out_nodes) return;

    // Indici dei nodi figli (sinistro e destro)
    uint left_idx = gid * 2;
    uint right_idx = left_idx + 1;

    // Nodo spaiato promosso immediatamente al livello superiore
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


// Funzione di supporto per la compressione
uint8 compress_pair(uint8 left, uint8 right, uint flags) {
    uint16 m_vec = (uint16)(left, right);
    uint16 v_state = (uint16)(IV.s0123, IV.s4567, IV.s0123, (uint4)(0u, 0u, 64u, flags));
    
    #pragma unroll
    for (int r = 0; r < 7; r++) {
        if (r > 0) m_vec = shuffle(m_vec, MSG_PERMUTATION);
        uint4 v0 = v_state.s0123; uint4 v1 = v_state.s4567; uint4 v2 = v_state.s89ab; uint4 v3 = v_state.scdef;
        g_vector(&v0, &v1, &v2, &v3, m_vec.s0246, m_vec.s1357);
        v_state = shuffle((uint16)(v0, v1, v2, v3), DIAG_MASK);
        
        v0 = v_state.s0123; v1 = v_state.s4567; v2 = v_state.s89ab; v3 = v_state.scdef;
        g_vector(&v0, &v1, &v2, &v3, m_vec.s8ace, m_vec.s9bdf);
        v_state = shuffle((uint16)(v0, v1, v2, v3), COL_MASK);
    }
    return (uint8)(v_state.s0123 ^ v_state.s89ab, v_state.s4567 ^ v_state.scdef);
}

// Kernel di riduzione ad albero con uso della local memory
kernel void reduce_lmem(global const uint8 * restrict in_cv, global uint8 * restrict out_cv, uint n_nodes, uint is_last_merge, local uint8 * restrict lmem) {
    const int tid = get_local_id(0);
    const int lws = get_local_size(0);
    const int gid = get_group_id(0);

    // Caricamento da memoria globale a locale
    uint left = (gid * lws + tid) * 2;
    uint right = left + 1;

    // Caricamento in lmem + Prima riduzione
    uint8 res = (uint8)(0u);
    if (left < n_nodes) {
        if (right < n_nodes) {
            uint flags = (is_last_merge && n_nodes <= 2) ? (4 | 8) : 4;
            res = compress_pair(in_cv[left], in_cv[right], flags);
        } else {
            res = in_cv[left]; // Nodo spaiato
        }
    }
    lmem[tid] = res;

    // Numero di nodi genitori
    uint n_parents = (n_nodes + 1) / 2;
    // Indice del primo nodo genitore
    uint start_parent = gid * lws;
    // Numero corrente (effettivo) di nodi da elaborare
    uint current_nodes = (start_parent < n_parents) ? min((uint)lws, n_parents - start_parent) : 0;

    // Riduzione ad albero interna al work group
    while (current_nodes > 1) {
        // Sincronizzazione che assicura la visibilità delle scritture precedenti
        barrier(CLK_LOCAL_MEM_FENCE); 
        
        // Numero di nodi del prossimo livello dell'albero
        uint next_nodes = (current_nodes + 1) / 2;
        // Flag che indica se il wi ha dati da elaborare
        bool active = (tid < next_nodes);

        if (active) {
            uint left = tid * 2;
            uint right = left + 1;

            res = lmem[left];
            if (right < current_nodes) {
                uint flags = (is_last_merge && next_nodes == 1) ? (4 | 8) : 4;
                res = compress_pair(lmem[left], lmem[right], flags);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (active) lmem[tid] = res;
        current_nodes = next_nodes;
    }

    // Scrittura del risultato del wg in memoria globale
    if (tid == 0 && current_nodes > 0) {
        out_cv[gid] = lmem[0];
    }
}


// Kernel di riduzione con sliding window e local memory
kernel void reduce_sliding_window(global const uint8 * restrict in_cv, global uint8 * restrict out_cv, uint n_in_nodes, uint is_last_merge, local uint8 * restrict lmem) {
    const int tid = get_local_id(0);
    const int lws = get_local_size(0);
    const int gid = get_group_id(0);
    // Numero di work group lanciati
    const int num_groups = get_num_groups(0);

    // Numero di nodi elaborati all'interno di una finestra
    uint n_nodes = lws * 2;
    // Stride di ogni wg, ovvero distanza tra le finestre elaborate da un singolo wg
    uint stride = num_groups * n_nodes;
    // Indice di partenza della finestra per il wg corrente
    uint base = gid * n_nodes;
    // Indice (globale) di output
    uint out = gid;

    while (base < n_in_nodes) {
        // Fase di caricamento da global a local memory e prima compressione
        uint left = base + (tid * 2);
        uint right = left + 1;

        uint8 res = (uint8)(0u);
        if (left < n_in_nodes) {
            if (right < n_in_nodes) {
                uint flags = (is_last_merge && n_in_nodes <= 2) ? (4 | 8) : 4;
                res = compress_pair(in_cv[left], in_cv[right], flags);
            } else {
                res = in_cv[left];
            }
        }
        lmem[tid] = res;

        bool full_window = (n_in_nodes - base >= n_nodes);
        uint current_nodes = full_window ? (n_nodes / 2) : ((n_in_nodes - base + 1) / 2);

        // Riduzione ad albero interna al work group
        while (current_nodes > 1) {
            barrier(CLK_LOCAL_MEM_FENCE);
            
            uint next_nodes = (current_nodes + 1) / 2;
            bool active = (tid < next_nodes);

            if (active) {
                left = tid * 2;
                right = left + 1;

                res = lmem[left];
                if (right < current_nodes) {
                    uint flags = (is_last_merge && next_nodes == 1) ? (4 | 8) : 4;
                    res = compress_pair(lmem[left], lmem[right], flags);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (active) lmem[tid] = res;

            current_nodes = next_nodes;
        }

        // Scrittura del risultato parziale del wg (associato alla finestra corrente)
        if (tid == 0 && current_nodes > 0) {
            out_cv[out] = lmem[0];
        }

        // Avanzamento della finestra
        base += stride;
        // Avanzamento dell'indice di output
        out += num_groups;
        
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}