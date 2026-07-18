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

NUM_RUNS = 10  # Numero di iterazioni per la media temporale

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

# Compressione di N coppie di nodi figli in N nodi genitori.
def host_compress(left_cvs, right_cvs, is_last_merge=False):
    N = left_cvs.shape[0]
    
    # Inizializzazione dello stato v
    v = np.empty((N, 16), dtype=np.uint32)
    v[:, 0:8] = IV        
    v[:, 8:12] = IV[0:4]
    v[:, 12:14] = 0  
    v[:, 14] = 64         
    v[:, 15] = 12 if is_last_merge else 4
    
    # Unione orrizontale dei CV dei nodi figli
    m = np.hstack((left_cvs, right_cvs))
    
    # Esecuzione dei 7 round di compressione su tutta la matrice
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
        
        # Gestione del numero di chunk pari/dispari
        is_even = (n_nodes % 2 == 0)
        end_idx = None if is_even else -1
        
        left_cvs = current_level[0:end_idx:2]
        right_cvs = current_level[1:end_idx:2]
        
        parent_nodes = host_compress(left_cvs, right_cvs, is_last_merge)
        
        # Se rimane un ultimo nodo dispari lo si accoda
        current_level = parent_nodes if is_even else np.vstack((parent_nodes, current_level[-1:]))
            
    return current_level[0]

def create_file(filename, size_bytes):
    print(f"Generazione file di test '{filename}' di dimensione {size_bytes} (byte)...")
    with open(filename, "wb") as f:
        f.write(os.urandom(size_bytes))

def main(file_size):
    filename = "input_test.bin"
    create_file(filename, file_size) 
    
    n_chunks = (file_size + 1023) // 1024
    print(f"Numero totale di chunk: {n_chunks}\n")

    with open(filename, "rb") as f:
        raw_data = f.read()
    
    print("[*] Benchmarking della funzione blake3 ufficiale ...")
    blake3_times = []
    
    blake3(raw_data).hexdigest() # Benchmark

    for _ in range(NUM_RUNS):
        blake3_start = time.perf_counter()
        expected_hash = blake3(raw_data).hexdigest()
        blake3_end = time.perf_counter()
        blake3_times.append((blake3_end - blake3_start) * 1000)
        
    blake3_mean = np.mean(blake3_times)
    
    # Inizializzazione OpenCL
    platforms = cl.get_platforms()
    if not platforms:
        print("Nessuna piattaforma OpenCL trovata.")
        return
    device = platforms[0].get_devices()[0]
    ctx = cl.Context([device])
    queue = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
    
    # Buffer GPU
    mf = cl.mem_flags
    in_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.ALLOC_HOST_PTR, size=file_size)
    in_mapped, map_event = cl.enqueue_map_buffer(
        queue, in_buf, cl.map_flags.WRITE, offset=0, shape=(file_size,), dtype=np.uint8
    )
    map_event.wait()
    with open(filename, "rb") as f:
        with in_mapped.base:
            f.readinto(in_mapped)
    out_buf = cl.Buffer(ctx, mf.WRITE_ONLY | mf.ALLOC_HOST_PTR, size=n_chunks * 8 * 4)
    
    # Lista dei kernel da testare
    kernels = ["seconda.cl", "seconda_v2.cl", "seconda_v3.cl"]
    bench_results = {
        "blake3": {"time": blake3_mean, "status": "REFERENCE"}
    }
    
    for kernel in kernels:
        if not os.path.exists(kernel):
            print(f"[-] Saltato {kernel}: kernel non trovato.")
            continue
            
        print(f"[*] Compilazione e benchmarking di {kernel}...")
        with open(kernel, "r") as f:
            kernel_src = f.read()
            
        try:
            prg = cl.Program(ctx, kernel_src).build()
            knl = prg.compress_chunks
        except Exception as e:
            print(f"[-] Compilazione fallita per {kernel}:{e}")
            continue
            
        # Warmup GPU
        knl(queue, (n_chunks,), None, in_buf, out_buf, np.uint32(n_chunks), np.uint32(file_size)).wait()
        
        # Benchmark effettivo (End-to-End)
        execution_times = []
        kernel_times = []
        for _ in range(NUM_RUNS):
            kernel_start = time.perf_counter()
            
            # Esecuzione Kernel
            event = knl(queue, (n_chunks,), None, in_buf, out_buf, np.uint32(n_chunks), np.uint32(file_size))
            event.wait()
            kernel_times.append((event.profile.end - event.profile.start) * 1e-6)
            
            # Trasferimento risultati
            out_mapped, map_out_event = cl.enqueue_map_buffer(
                queue, out_buf, cl.map_flags.READ, 
                offset=0, shape=(n_chunks * 8,), dtype=np.uint32
            )
            map_out_event.wait()
            with out_mapped.base:
                cvs = out_mapped.reshape(n_chunks, 8)
            
            # Riduzione (Eseguita in Python/Numpy)
            # Questa parte è ora inclusa nel tempo totale del benchmark GPU
            cpu_hash = reduce_vec(cvs)
            
            kernel_end = time.perf_counter()
            execution_times.append((kernel_end - kernel_start) * 1000)
            
        avg_kernel = np.mean(kernel_times)
        avg_time = np.mean(execution_times)
        
        bench_results[kernel] = {"time": avg_time, "kernel_time": avg_kernel}
        
    # --- TABELLA RIASSUNTIVA ---
    print("\n================ STATISTICHE DI PERFORMANCE ================")
    print(f"{'Identificatore / Kernel':<23} | {'Tempo Kernel (ms)':<20} | {'Tempo Totale (ms)':<10}")
    print("-" * 62)
    
    # Stampa prima il riferimento ufficiale
    res_off = bench_results["blake3"]
    print(f"{'blake3 ufficiale':<23} | .................... | {res_off['time']:<10.4f}")
    print("-" * 62)
    
    # Stampa i risultati dei kernel GPU
    for k_name, data in bench_results.items():
        if k_name == "blake3":
            continue
        print(f"{k_name:<23} | {data['kernel_time']:<20.4f} | {data['time']:<10.4f}")
    print("============================================================")
    
    if os.path.exists(filename):
        os.remove(filename)

if __name__ == "__main__":
    # I nomi dei kernel, in questo caso, sono hardcodati
    if len(sys.argv) < 2:
        print(f"Uso: python {sys.argv[0]} <dimensione_file_byte>")
        sys.exit(1)
    
    try:
        file_size = int(sys.argv[1])
        if file_size <= 0: raise ValueError
    except ValueError:
        print("Errore: la dimensione del file deve essere un intero positivo.")
        sys.exit(1)
        
    main(file_size)