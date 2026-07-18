import sys
import pyopencl as cl
import numpy as np
import os
import time
from blake3 import blake3

np.seterr(over='ignore')

def create_dummy_file(filename, size_bytes):
    print(f"Generazione file di test '{filename}' di dimensione {size_bytes / (1024*1024):.2f} MB...")
    with open(filename, "wb") as f:
        f.write(os.urandom(size_bytes))

# Esecuzione della riduzione in base alla strategia scelta
def run_gpu_pipeline(queues, prg, dev_in_bufs, host_bufs, out_buf, reduce_buf, filename, file_size, n_chunks, strategy):
    host_start = time.perf_counter()
    
    # Leggiamo la dimensione del buffer allocato nel main
    SECTION_SIZE = dev_in_bufs[0].size 
    n_sections = int(np.ceil(file_size / SECTION_SIZE))
    chunks_per_section = SECTION_SIZE // 1024
    
    compress_kernel = cl.Kernel(prg, "compress_chunks")
    kernel_time = 0
    
    # Array per salvare gli eventi dei kernel associati a ciascuna coda (0 o 1)
    kernel_events = [None, None]
    
    # --- STREAMING & COMPRESSIONE ---
    with open(filename, "rb") as f:
        for s in range(n_sections):
            side = s % 2 
            q = queues[side]
            dbuf = dev_in_bufs[side]
            hbuf = host_bufs[side]
            
            # Se questa coda ha un'operazione precedente attiva, attendiamo che finisca
            if kernel_events[side] is not None:
                kernel_events[side].wait()
                kernel_time += (kernel_events[side].profile.end - kernel_events[side].profile.start) * 1e-6
                kernel_events[side] = None
            
            bytes_to_read = min(SECTION_SIZE, file_size - s * SECTION_SIZE)
            section_chunks = int(np.ceil(bytes_to_read / 1024))
            global_chunk_offset = s * chunks_per_section
            
            bytes_to_copy = section_chunks * 1024
            hbuf[bytes_to_read:bytes_to_copy] = 0
            # Lettura da disco
            f.readinto(hbuf[:bytes_to_read])
            
            cl.enqueue_copy(q, dbuf, hbuf[:bytes_to_copy], is_blocking=False)
            
            section_byte_offset = np.uint64(s * SECTION_SIZE)
            is_last_section = np.uint32(1 if s == n_sections - 1 else 0)
            chunk_offset = np.uint64(global_chunk_offset) 

            kernel_events[side] = compress_kernel(q, (section_chunks,), None, dbuf, out_buf, np.uint32(section_chunks), np.uint64(file_size), section_byte_offset, is_last_section, chunk_offset)
            
    for ev in kernel_events:
        if ev is not None:
            ev.wait()
            kernel_time += (ev.profile.end - ev.profile.start) * 1e-6


    # --- RIDUZIONE AD ALBERO ---
    q_red = queues[0]
    
    if n_chunks == 1:
        final_buf = out_buf
    else:
        curr_in_buf, curr_out_buf = out_buf, reduce_buf
        current_nodes = n_chunks
        
        while current_nodes > 1:
            if strategy == "vectorized":
                next_nodes = (current_nodes + 1) // 2
                is_last = 1 if next_nodes == 1 else 0
                reduce_kernel = cl.Kernel(prg, "reduce_vectorized")
                ev = reduce_kernel(q_red, (next_nodes,), None, curr_in_buf, curr_out_buf, np.uint32(current_nodes), np.uint32(is_last))
            
            elif strategy == "lmem":
                lws_val = 128
                num_groups = (current_nodes + (2 * lws_val) - 1) // (2 * lws_val)
                gws_val = num_groups * lws_val
                is_last = 1 if num_groups == 1 else 0
                
                reduce_kernel = cl.Kernel(prg, "reduce_lmem")
                lmem_arg = cl.LocalMemory(lws_val * 32)
                ev = reduce_kernel(q_red, (gws_val,), (lws_val,), curr_in_buf, curr_out_buf, np.uint32(current_nodes), np.uint32(is_last), lmem_arg)
                next_nodes = num_groups
                
            elif strategy == "sliding":
                lws_val = 128
                num_groups = 64
                gws_val = num_groups * lws_val
                num_outputs = (current_nodes + 255) // 256
                is_last = 1 if num_outputs == 1 else 0
                
                reduce_kernel = cl.Kernel(prg, "reduce_sliding_window")
                lmem_arg = cl.LocalMemory(lws_val * 32)
                ev = reduce_kernel(q_red, (gws_val,), (lws_val,), curr_in_buf, curr_out_buf, np.uint32(current_nodes), np.uint32(is_last), lmem_arg)
                next_nodes = num_outputs
                
            ev.wait()
            kernel_time += (ev.profile.end - ev.profile.start) * 1e-6
            current_nodes = next_nodes
            curr_in_buf, curr_out_buf = curr_out_buf, curr_in_buf
            
        final_buf = curr_in_buf

    hash_buffer = np.empty(8, dtype=np.uint32)
    cl.enqueue_copy(q_red, hash_buffer, final_buf, src_offset=0)
    q_red.finish()
    
    host_end = time.perf_counter()
    gpu_hash = hash_buffer.tobytes().hex()
    
    return gpu_hash, kernel_time, (host_end - host_start) * 1000


def main():
    if len(sys.argv) < 3:
        print(f"Uso: python {sys.argv[0]} <file_kernel.cl> <dimensione_file_byte>")
        sys.exit(1)
        
    cl_filename, file_size = sys.argv[1], int(sys.argv[2])
    filename = "input_test.bin"
    create_dummy_file(filename, file_size)

    platforms = cl.get_platforms()
    if not platforms: return
    device = platforms[0].get_devices()[0]
    ctx = cl.Context([device])

    if not os.path.exists(cl_filename):
        raise FileNotFoundError(f"File '{cl_filename}' non trovato.")
    with open(cl_filename, 'r') as f:
        prg = cl.Program(ctx, f.read()).build()

    n_chunks = (file_size + 1023) // 1024
    print(f"File di test pronto. Numero totale di chunk da elaborare: {n_chunks}")

    SECTION_SIZE = 1 * 1024 * 1024 * 1024 # 1 GB
    
    queue0 = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
    queue1 = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
    queues = [queue0, queue1]
    
    in_buf_0 = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, size=SECTION_SIZE)
    in_buf_1 = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, size=SECTION_SIZE)
    dev_in_bufs = [in_buf_0, in_buf_1]
    
    pinned_mem_0 = cl.Buffer(ctx, cl.mem_flags.READ_WRITE | cl.mem_flags.ALLOC_HOST_PTR, size=SECTION_SIZE)
    pinned_mem_1 = cl.Buffer(ctx, cl.mem_flags.READ_WRITE | cl.mem_flags.ALLOC_HOST_PTR, size=SECTION_SIZE)
    
    # Mappiamo i buffer per ottenere viste NumPy
    host_buf_0, _ = cl.enqueue_map_buffer(queue0, pinned_mem_0, cl.map_flags.WRITE, 0, SECTION_SIZE, dtype=np.uint8, is_blocking=True)
    host_buf_1, _ = cl.enqueue_map_buffer(queue1, pinned_mem_1, cl.map_flags.WRITE, 0, SECTION_SIZE, dtype=np.uint8, is_blocking=True)
    host_bufs = [host_buf_0, host_buf_1]
    
    out_buf = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, size=n_chunks * 32)
    reduce_buf = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, size=n_chunks * 32)

    # --- BENCHMARK CPU ---
    print("Esecuzione BLAKE3 ufficiale (CPU Streaming)...")
    blake_start = time.perf_counter()
    hasher = blake3()
    with open(filename, "rb") as f:
        while True:
            chunk = f.read(1 * 1024 * 1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    expected_hash = hasher.hexdigest()
    blake_end = time.perf_counter()
    blake_time = (blake_end - blake_start) * 1000

    # --- BENCHMARK GPU ---
    strategies = ["vectorized", "lmem", "sliding"]
    results = {}

    for idx, strat in enumerate(strategies, start=2):
        print(f"[{idx}/4] Esecuzione Custom GPU ({strat}) in Streaming...")
        k_array, tot_array = [], []
        
        for _ in range(5):
            res_hash, k_time, tot_time = run_gpu_pipeline(
                queues, prg, dev_in_bufs, host_bufs, out_buf, reduce_buf, 
                filename, file_size, n_chunks, strat
            )
            k_array.append(k_time)
            tot_array.append(tot_time)
            
        k_time = np.mean(k_array)
        tot_time = np.mean(tot_array)
        results[strat] = {"hash": res_hash, "k_time": k_time, "tot_time": tot_time}

    if os.path.exists(filename):
        os.remove(filename)

    # STAMPA FINALE
    size_gb = file_size / (1024 * 1024 * 1024)
    print("\n" + "="*70 + f"\n{'STRATEGIA':<28} | {'TEMPO (ms)':<15} | {'BANDA (GB/s)':<18}\n" + "-"*70)
    print(f"{'Blake3 Ufficiale (CPU)':<28} | {blake_time:>11.4f} ms | {size_gb / (blake_time / 1000.0):>14.4f} GB/s")
    for strat in strategies:
        print(f"GPU {strat.capitalize()} (Kernel) | {results[strat]['k_time']:>11.4f} ms | {size_gb / (results[strat]['k_time'] / 1000.0):>14.4f} GB/s")
        print(f"GPU {strat.capitalize()} (Pipeline)| {results[strat]['tot_time']:>11.4f} ms | {size_gb / (results[strat]['tot_time'] / 1000.0):>14.4f} GB/s")
    print("="*70)

    print("\n--- VERIFICA HASH ---")
    print(f"Atteso (CPU Reference):   {expected_hash}")
    all_correct = True
    for strat in strategies:
        print(f"Ottenuto (GPU {strat}): {results[strat]['hash']}")
        if results[strat]['hash'] != expected_hash: all_correct = False

    print("Successo -> Match tra gli hash calcolati." if all_correct else "Errore -> Mismatch tra gli hash calcolati.")

if __name__ == "__main__":
    main()