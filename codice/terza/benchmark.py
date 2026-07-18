import pyopencl as cl
import numpy as np
import os
import sys
import time
from blake3 import blake3

IV = np.array([
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
], dtype=np.uint32)

MSG_PERMUTATION = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]

def g_vec(v, a, b, c, d, mx, my):
    v[:, a] += v[:, b] + mx
    v[:, d] ^= v[:, a]
    v[:, d] = (v[:, d] >> 16) | (v[:, d] << 16)
    
    v[:, c] += v[:, d]
    v[:, b] ^= v[:, c]
    v[:, b] = (v[:, b] >> 12) | (v[:, b] << 20)
    
    v[:, a] += v[:, b] + my
    v[:, d] ^= v[:, a]
    v[:, d] = (v[:, d] >> 8) | (v[:, d] << 24)
    
    v[:, c] += v[:, d]
    v[:, b] ^= v[:, c]
    v[:, b] = (v[:, b] >> 7) | (v[:, b] << 25)

def host_compress(left_cvs, right_cvs, is_last_merge=False):
    N = left_cvs.shape[0]
    
    v = np.empty((N, 16), dtype=np.uint32)
    v[:, 0:8] = IV        
    v[:, 8:12] = IV[0:4]
    v[:, 12:14] = 0  
    v[:, 14] = 64         
    v[:, 15] = 12 if is_last_merge else 4
    
    m = np.hstack((left_cvs, right_cvs))
    
    for round_idx in range(7):
        g_vec(v, 0, 4, 8, 12,  m[:, 0],  m[:, 1])
        g_vec(v, 1, 5, 9, 13,  m[:, 2],  m[:, 3])
        g_vec(v, 2, 6, 10, 14, m[:, 4],  m[:, 5])
        g_vec(v, 3, 7, 11, 15, m[:, 6],  m[:, 7])
        g_vec(v, 0, 5, 10, 15, m[:, 8],  m[:, 9])
        g_vec(v, 1, 6, 11, 12, m[:, 10], m[:, 11])
        g_vec(v, 2, 7, 8, 13,  m[:, 12], m[:, 13])
        g_vec(v, 3, 4, 9, 14,  m[:, 14], m[:, 15])
        
        if round_idx < 6:
            m = m[:, MSG_PERMUTATION]
            
    return v[:, 0:8] ^ v[:, 8:16]

# Riduzione ad albero binario su CPU con vettorizzazione NumPy
def reduce_vec(initial_cvs):
    current_level = initial_cvs
    
    while current_level.shape[0] > 1:
        n_nodes = current_level.shape[0]
        next_nodes = (n_nodes + 1) // 2
        is_last_merge = (next_nodes == 1)
        
        is_even = (n_nodes % 2 == 0)
        end_idx = None if is_even else -1
        
        left_cvs = current_level[0:end_idx:2]
        right_cvs = current_level[1:end_idx:2]
        
        parent_nodes = host_compress(left_cvs, right_cvs, is_last_merge)
        
        current_level = parent_nodes if is_even else np.vstack((parent_nodes, current_level[-1:]))
            
    return current_level[0]

def create_dummy_file(filename, size_bytes):
    print(f"Generazione file di test '{filename}' di dimensione {size_bytes} (in byte)...")
    with open(filename, "wb") as f:
        f.write(os.urandom(size_bytes))

def main(cl_filename, file_size):
    filename = "input_test.bin"
    create_dummy_file(filename, file_size) 

    platforms = cl.get_platforms()
    if not platforms:
        print("Nessuna piattaforma OpenCL trovata.")
        return
    device = platforms[0].get_devices()[0]
    ctx = cl.Context([device])
    queue = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)

    if not os.path.exists(cl_filename):
        raise FileNotFoundError(f"Assicurati che il file '{cl_filename}' sia nella stessa directory.")

    with open(cl_filename, 'r') as f:
        cl_source = f.read()
    prg = cl.Program(ctx, cl_source).build()

    n_chunks = (file_size + 1023) // 1024
    print(f"File di test pronto. Numero totale di chunk da elaborare: {n_chunks}")
    
    mf = cl.mem_flags
    size_reduction_data = n_chunks * 8 * 4
    in_buf_size = max(file_size, size_reduction_data)

    in_buf = cl.Buffer(ctx, mf.READ_WRITE | mf.ALLOC_HOST_PTR, size=in_buf_size)
    out_buf = cl.Buffer(ctx, mf.READ_WRITE | mf.ALLOC_HOST_PTR, size=size_reduction_data)

    in_mapped, map_event = cl.enqueue_map_buffer(queue, in_buf, cl.map_flags.WRITE, 0, (file_size,), np.uint8)
    map_event.wait()
    with open(filename, "rb") as f:
        with in_mapped.base:
            f.readinto(in_mapped)
    
    print("Esecuzione BLAKE3 ufficiale ...")
    blake_start = time.perf_counter()
    expected_hash = blake3(in_mapped).hexdigest()
    blake_end = time.perf_counter()
    blake_time = (blake_end - blake_start) * 1000
    blake_bw = (file_size / 1e9) / (blake_time / 1000.0)

    # Strutture per la media delle 5 esecuzioni GPU
    n_runs = 5
    gpu_times = []
    kernel_times = []
    gpu_hash = ""
    kernel_space = 0

    print(f"Inizio benchmarking GPU ({n_runs} esecuzioni)...")
    for run in range(n_runs):
        in_mapped, map_event = cl.enqueue_map_buffer(queue, in_buf, cl.map_flags.WRITE, 0, (file_size,), np.uint8)
        map_event.wait()
        with open(filename, "rb") as f:
            with in_mapped.base:
                f.readinto(in_mapped)

        gpu_start = time.perf_counter()
        compress_kernel = cl.Kernel(prg, "compress_chunks")
        
        event_comp = compress_kernel(queue, (n_chunks,), None, in_buf, out_buf, np.uint32(n_chunks), np.uint32(file_size))
        event_comp.wait()

        # Estrazione del risultato intermedio per la riduzione su CPU
        if run == 0:
            out_mapped, map_out_event = cl.enqueue_map_buffer(queue, out_buf, cl.map_flags.READ, offset=0, shape=(n_chunks * 8,), dtype=np.uint32)
            map_out_event.wait()
            with out_mapped.base:
                cvs = out_mapped.reshape(n_chunks, 8).copy()

        kernel_space = 0
        kernel_time = 0

        if n_chunks == 1:
            final_buf = out_buf
        else:
            current_in_buf = out_buf
            current_out_buf = in_buf
            current_nodes = n_chunks
            
            reduce_kernel = cl.Kernel(prg, "reduce_level")
            
            while current_nodes > 1:
                next_nodes = (current_nodes + 1) // 2
                is_last_merge = 1 if next_nodes == 1 else 0
                
                if current_nodes % 2 == 0:
                    kernel_space += next_nodes * 96
                else:
                    kernel_space += (next_nodes - 1) * 96 + 64
                
                event_red = reduce_kernel(queue, (next_nodes,), None, current_in_buf, current_out_buf, np.uint32(current_nodes), np.uint32(is_last_merge))
                event_red.wait()
                kernel_time += (event_red.profile.end - event_red.profile.start) * 1e-6
                
                current_in_buf, current_out_buf = current_out_buf, current_in_buf
                current_nodes = next_nodes
                
            final_buf = current_in_buf

        # Mappatura finale per estrarre l'hash calcolato (salviamo l'ultimo per il controllo coerenza)
        out_mapped_final, map_out_final_event = cl.enqueue_map_buffer(queue, final_buf, cl.map_flags.READ, 0, (8,), np.uint32)
        map_out_final_event.wait()

        queue.finish()
        gpu_end = time.perf_counter()
        
        # Salviamo i tempi e i dati di questa iterazione
        gpu_times.append((gpu_end - gpu_start) * 1000)
        kernel_times.append(kernel_time)
        
        with out_mapped_final.base:
            gpu_hash = out_mapped_final.tobytes().hex()

    gpu_time = np.mean(gpu_times)
    kernel_time = np.mean(kernel_times)
    gpu_bw = ((file_size + kernel_space) / 1e9) / (gpu_time / 1000.0)
    
    print("Inizio riduzione ad albero binario su CPU...")
    cpu_start = time.perf_counter()
    cpu_hash = reduce_vec(cvs).tobytes().hex()
    cpu_end = time.perf_counter()
    cpu_time = (cpu_end - cpu_start) * 1000.0
        
    print("\n" + "="*50)
    print("                     BENCHMARK")
    print("="*50)
    print(f"Dimensione file elaborato: {file_size} byte")
    print(f"Numero totale di chunk:    {n_chunks}")
    print(f"Numero di iterazioni GPU:  {n_runs}")
    print("-"*50)
    print("Riduzione ad albero:")
    print(f"   -> su CPU:            {cpu_time:.4f} ms")
    print(f"   -> su GPU (kernel):   {kernel_time:.4f} ms")
    print("-"*50)
    print(f"Blake3 Ufficiale: {blake_time:.4f} ms | Banda Passante: {blake_bw:.2f} GB/s")
    print(f"Pipeline GPU:     {gpu_time:.4f} ms | Banda Passante: {gpu_bw:.2f} GB/s")
    print("="*50 + "\n")
    
    print("--- CONFRONTO INTEGRITÀ HASH ---")
    print(f"Atteso (Blake3 Ufficiale):   {expected_hash}")
    print(f"Ottenuto (Riduzione CPU):    {cpu_hash}")
    print(f"Ottenuto (Riduzione GPU):    {gpu_hash}")
    
    if os.path.exists(filename):
        os.remove(filename)
        
    if cpu_hash == gpu_hash and gpu_hash == expected_hash:
        print("\n[+] Gli hash coincidono su tutte le piattaforme.")
    else:
        print("\n[-] Discordanza nel calcolo finale degli hash.")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(f"Uso: python {sys.argv[0]} <file_kernel.cl> <dimensione_file_byte>")
        sys.exit(1)
    main(sys.argv[1], int(sys.argv[2]))