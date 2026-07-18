import sys
import pyopencl as cl
import numpy as np
import os
import time
from blake3 import blake3
np.seterr(over='ignore') # per non mostrare i warning di overflow

IV = np.array([
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
], dtype=np.uint32)

MSG_PERMUTATION = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]

def g_host(v, a, b, c, d, mx, my):
    def rotate_right(x, n):
        return ((x >> n) | (x << (32 - n))) & 0xFFFFFFFF
    
    v[a] = (v[a] + v[b] + mx) & 0xFFFFFFFF
    v[d] = rotate_right(v[d] ^ v[a], 16)
    v[c] = (v[c] + v[d]) & 0xFFFFFFFF
    v[b] = rotate_right(v[b] ^ v[c], 12)
    v[a] = (v[a] + v[b] + my) & 0xFFFFFFFF
    v[d] = rotate_right(v[d] ^ v[a], 8)
    v[c] = (v[c] + v[d]) & 0xFFFFFFFF
    v[b] = rotate_right(v[b] ^ v[c], 7)


def host_compress(left_cv, right_cv, is_root=False):
    # Unione dei CV dei nodi figli
    m = np.concatenate([left_cv, right_cv]).astype(np.uint32)
    
    # PARENT = 4, ROOT = 8
    flags = (4 | 8) if is_root else 4  
    
    # Inizializzazione compatta dello stato v
    v = np.array([*IV, *IV[0:4], 0, 0, 64, flags], dtype=np.uint32)

    for round_idx in range(7): 
        # Colonne
        g_host(v, 0, 4, 8, 12, m[0], m[1])
        g_host(v, 1, 5, 9, 13, m[2], m[3])
        g_host(v, 2, 6, 10, 14, m[4], m[5])
        g_host(v, 3, 7, 11, 15, m[6], m[7])
        
        # Diagonali
        g_host(v, 0, 5, 10, 15, m[8], m[9])
        g_host(v, 1, 6, 11, 12, m[10], m[11])
        g_host(v, 2, 7, 8, 13, m[12], m[13])
        g_host(v, 3, 4, 9, 14, m[14], m[15])

        if round_idx < 6:
            m = m[MSG_PERMUTATION]

    return v[0:8] ^ v[8:16]

def create_file(filename, size_bytes):
    print(f"Generazione file di test '{filename}' di dimensione {size_bytes} (byte)...")
    with open(filename, "wb") as f:
        f.write(os.urandom(size_bytes))

def main(cl_filename, file_size):
    filename = "input_test.bin"
    create_file(filename, file_size) 

    # Inizializzazione del contesto OpenCL
    platforms = cl.get_platforms()
    if not platforms:
        print("Nessuna piattaforma OpenCL trovata.")
        return
    device = platforms[0].get_devices()[0]
    #print(f"Dispositivo in uso: {device.name} ({device.vendor})")
    ctx = cl.Context([device])
    queue = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)

    # Lettura codice device
    if not os.path.exists(cl_filename):
        raise FileNotFoundError(f"Assicurati che il file '{cl_filename}' sia nella stessa directory di questo script.")
    with open(cl_filename, 'r') as f:
        cl_source = f.read()
    prg = cl.Program(ctx, cl_source).build()

    # Calcolo numero di chunk
    n_chunks = (file_size + 1023) // 1024
    print(f"File di test pronto. Numero totale di chunk da elaborare: {n_chunks}")
    
    # Lettura del file in un array NumPy
    with open(filename, "rb") as f:
        host_data = np.frombuffer(f.read(), dtype=np.uint8)

    # Buffer per I/O CPU-GPU
    mf = cl.mem_flags
    in_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=host_data) # copia implicita
    out_buf = cl.Buffer(ctx, mf.WRITE_ONLY, size=n_chunks * 8 * 4) # 8 uint32 per ogni chunk

    # Array NumPy per risultati ottenuti da GPU
    cvs = np.empty(n_chunks * 8, dtype=np.uint32)

    # Inizio benchmark
    time_start = time.perf_counter()

    # Esecuzione Kernel
    print("Lancio del kernel di compressione dei chunk su GPU...")
    event = prg.compress_chunks(queue, (n_chunks,), None, in_buf, out_buf, np.uint32(n_chunks), np.uint32(file_size))
    
    # Copia esplicita Device -> Host
    cl.enqueue_copy(queue, cvs, out_buf)
    queue.finish()

    kernel_time = (event.profile.end - event.profile.start) * 1e-6
    print(f"Tempo Kernel: {kernel_time:.4f} ms")

    # Riduzione
    print("Inizio riduzione ad albero binario su CPU...")
    cvs_matrix = cvs.reshape(n_chunks, 8)
    tree_level = list(cvs_matrix)
    while len(tree_level) > 1:
        next_level = []
        is_last_merge = (len(tree_level) == 2)
        for i in range(0, len(tree_level), 2):
            if i + 1 < len(tree_level):
                next_level.append(host_compress(tree_level[i], tree_level[i+1], is_root=is_last_merge))
            else:
                next_level.append(tree_level[i])
        tree_level = next_level
    root_cv = tree_level[0]

    time_end = time.perf_counter()
    time_total = (time_end - time_start) * 1000
    print(f"Tempo Totale (Kernel + Riduzione): {time_total:.4f} ms")
    gpu_hash = root_cv.tobytes().hex()

    # Verifica ufficiale con BLAKE3
    blake_start = time.perf_counter()
    expected_hash = blake3(host_data).hexdigest()
    blake_end = time.perf_counter()
    blake_total = (blake_end - blake_start) * 1000
    print(f"Tempo Totale Blake: {blake_total:.4f} ms")

    print(f"\n--- CONFRONTO RISULTATI ---\nAtteso: {expected_hash}\nOttenuto: {gpu_hash}")
    print("Successo -> Match tra gli hash calcolati." if gpu_hash == expected_hash else "Errore -> Mismatch tra gli hash calcolati.")


if __name__ == "__main__":
    # Verifica che siano stati passati i parametri necessari
    if len(sys.argv) < 3:
        print(f"Uso: python {sys.argv[0]} <file_kernel.cl> <dimensione_file_byte>")
        sys.exit(1)
        
    kernel_file = sys.argv[1]
    file_size = int(sys.argv[2])
    if file_size <= 0:
        print("Errore: la dimensione del file deve essere un intero positivo.")
        sys.exit(1)
        
    main(kernel_file, file_size)