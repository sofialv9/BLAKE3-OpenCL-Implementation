import sys
import pyopencl as cl
import numpy as np
import os
import time
import mmap
from blake3 import blake3

np.seterr(over='ignore')

def create_dummy_file(filename, size_bytes):
    print(f"Generazione file di test '{filename}' di dimensione {size_bytes / (1024*1024):.2f} MB...")
    with open(filename, "wb") as f:
        f.write(os.urandom(size_bytes))

def run_gpu_pipeline(queues, prg, dev_in_bufs, mm_view, out_buf, reduce_buf, file_size, n_chunks, strategy):
    host_start = time.perf_counter()
    
    SECTION_SIZE = dev_in_bufs[0].size 
    n_sections = int(np.ceil(file_size / SECTION_SIZE))
    chunks_per_section = SECTION_SIZE // 1024
    
    compress_kernel = cl.Kernel(prg, "compress_chunks")
    
    # Liste per raccogliere gli eventi
    streaming_events = []
    reduction_events = []
    kernel_events = [None, None]
    
    # --- STREAMING E COMPRESSIONE ---
    for s in range(n_sections):
        side = s % 2
        q = queues[side]
        
        start_byte = s * SECTION_SIZE
        end_byte = min(start_byte + SECTION_SIZE, file_size)
        section_bytes = end_byte - start_byte
        section_chunks = int(np.ceil(section_bytes / 1024))
        
        # Nessun .wait() della CPU
        wait_list = [kernel_events[side]] if kernel_events[side] is not None else None
            
        # Sezione corrente
        section = mm_view[start_byte:end_byte]
        
        # Padding solo se la sezione è incompleta
        if section_bytes < section_chunks * 1024 :
            padded_section = np.zeros(section_chunks * 1024, dtype=np.uint8)
            padded_section[:section_bytes] = section
            copy_event = cl.enqueue_copy(q, dev_in_bufs[side], padded_section, is_blocking=False, wait_for=wait_list)
        else:
            copy_event = cl.enqueue_copy(q, dev_in_bufs[side], section, is_blocking=False, wait_for=wait_list)
        
        chunk_offset = s * chunks_per_section
        is_last_section = 1 if s == n_sections - 1 else 0
        
        # Il kernel dipende dal completamento della copia
        ev = compress_kernel(q, (section_chunks,), None, dev_in_bufs[side], out_buf, np.uint32(section_chunks), np.uint64(file_size), np.uint64(start_byte), np.uint32(is_last_section), np.uint64(chunk_offset), wait_for=[copy_event])
        kernel_events[side] = ev
        streaming_events.append(ev)
        
    # La riduzione deve attendere gli eventi associati allo streaming
    reduction_wait_list = [ev for ev in kernel_events if ev is not None]

    # --- RIDUZIONE AD ALBERO  ---
    q_red = queues[0] 
    if n_chunks == 1:
        final_buf = out_buf
    else:
        curr_in_buf, curr_out_buf = out_buf, reduce_buf
        current_nodes = n_chunks
        
        first_reduction = True
        while current_nodes > 1:
            # Solo il primo livello di riduzione attende gli eventi di streaming
            wait_args = reduction_wait_list if first_reduction else None
            first_reduction = False
            
            if strategy == "vectorized":
                next_nodes = (current_nodes + 1) // 2
                is_last = 1 if next_nodes == 1 else 0
                reduce_kernel = cl.Kernel(prg, "reduce_vectorized")
                ev = reduce_kernel(q_red, (next_nodes,), None, curr_in_buf, curr_out_buf, np.uint32(current_nodes), np.uint32(is_last), wait_for=wait_args)
            
            elif strategy == "lmem":
                lws = 256
                num_groups = (current_nodes + (2 * lws) - 1) // (2 * lws)
                gws = num_groups * lws
                is_last = 1 if num_groups == 1 else 0
                
                reduce_kernel = cl.Kernel(prg, "reduce_lmem")
                lmem_arg = cl.LocalMemory(lws * 32)
                ev = reduce_kernel(q_red, (gws,), (lws,), curr_in_buf, curr_out_buf, np.uint32(current_nodes), np.uint32(is_last), lmem_arg, wait_for=wait_args)
                next_nodes = num_groups
                
            elif strategy == "sliding":
                lws = 256

                cu = q_red.device.max_compute_units
                nwg = 8 * cu
                if nwg > current_nodes:
                    nwg = current_nodes
                else:
                    nwg = ((nwg + 15) // 16) * 16
                
                gws = nwg * lws
                
                # Ogni gruppo elabora (lws * 2) nodi
                out_nodes = (current_nodes + (lws * 2 - 1)) // (lws * 2)
                is_last = 1 if out_nodes == 1 else 0
                
                reduce_kernel = cl.Kernel(prg, "reduce_sliding_window")
                lmem_arg = cl.LocalMemory(lws * 32)
                ev = reduce_kernel(q_red, (gws,), (lws,), curr_in_buf, curr_out_buf, np.uint32(current_nodes), np.uint32(is_last), lmem_arg, wait_for=wait_args)
                next_nodes = out_nodes
                
            reduction_events.append(ev)
            current_nodes = next_nodes
            curr_in_buf, curr_out_buf = curr_out_buf, curr_in_buf
            
        final_buf = curr_in_buf

    hash_buffer = np.empty(8, dtype=np.uint32)
    cl.enqueue_copy(q_red, hash_buffer, final_buf, src_offset=0, is_blocking=True)
    
    host_end = time.perf_counter()
    gpu_hash = hash_buffer.tobytes().hex()
    
    kernel_time = 0
    for ev in streaming_events:
        kernel_time += (ev.profile.end - ev.profile.start) * 1e-6
    for ev in reduction_events:
        kernel_time += (ev.profile.end - ev.profile.start) * 1e-6
    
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
    print(f"File pronto. Numero totale di chunk da elaborare: {n_chunks}")

    queue0 = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
    queue1 = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
    queues = [queue0, queue1]

    SECTION_SIZE = 128 * 1024 * 1024 
    
    dev_in_bufs = [cl.Buffer(ctx, cl.mem_flags.READ_ONLY, size=SECTION_SIZE), cl.Buffer(ctx, cl.mem_flags.READ_ONLY, size=SECTION_SIZE)]
    
    out_buf = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, size=n_chunks * 32)
    reduce_buf = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, size=n_chunks * 32)

    # Apertura del file a basso livello ottimizzata per lettura sequenziale su Windows
    open_flags = os.O_RDONLY
    if hasattr(os, "O_SEQUENTIAL"):
        open_flags |= os.O_SEQUENTIAL
        
    fd_in = os.open(filename, open_flags)
    mm = mmap.mmap(fd_in, 0, access=mmap.ACCESS_READ)
    mm_view = np.frombuffer(mm, dtype=np.uint8)

    # --- BENCHMARK CPU ---
    print("Esecuzione BLAKE3 ufficiale (CPU Streaming)...")
    blake_start = time.perf_counter()
    hasher = blake3()
    hasher.update(mm_view)
    expected_hash = hasher.hexdigest()
    blake_end = time.perf_counter()
    blake_time = (blake_end - blake_start) * 1000

    # --- BENCHMARK GPU ---
    strategies = ["vectorized", "lmem", "sliding"]
    results = {}

    for idx, strat in enumerate(strategies, start=2):
        print(f"[{idx}/4] Esecuzione GPU ({strat}) ...")
        k_array, tot_array = [], []
        
        for _ in range(5):
            res_hash, k_time, tot_time = run_gpu_pipeline(
                queues, prg, dev_in_bufs, mm_view, out_buf, reduce_buf, 
                file_size, n_chunks, strat
            )
            k_array.append(k_time)
            tot_array.append(tot_time)
            
        results[strat] = {"hash": res_hash, "k_time": np.mean(k_array), "tot_time": np.mean(tot_array)}

    del mm_view 
    mm.close()
    os.close(fd_in)

    if os.path.exists(filename):
        os.remove(filename)

    # STAMPA RISULTATI
    size_gb = file_size / (1024 * 1024 * 1024)
    print("\n" + "="*75 + f"\n{'STRATEGIA':<32} | {'TEMPO (ms)':<15} | {'BANDA (GB/s)':<18}\n" + "-"*75)
    print(f"{'Blake3 Ufficiale (CPU)':<32} | {blake_time:>12.4f} ms | {size_gb / (blake_time / 1000.0):>14.4f} GB/s")
    for strat in strategies:
        kernel_label = f"GPU {strat.capitalize()} (Kernel)"
        pipeline_label = f"GPU {strat.capitalize()} (Pipeline)"
        k_time_str = f"{results[strat]['k_time']:.4f} ms"
        tot_time_str = f"{results[strat]['tot_time']:.4f} ms"
        print(f"{kernel_label:<32} | {k_time_str:>15} | {size_gb / (results[strat]['k_time'] / 1000.0):>14.4f} GB/s")
        print(f"{pipeline_label:<32} | {tot_time_str:>15} | {size_gb / (results[strat]['tot_time'] / 1000.0):>14.4f} GB/s")
    print("="*75)

    print("\n--- VERIFICA HASH ---")
    print(f"Atteso (CPU Reference):    {expected_hash}")
    all_correct = True
    for strat in strategies:
        print(f"{f"Ottenuto (GPU {strat}):":<26} {results[strat]['hash']}")
        if results[strat]['hash'] != expected_hash: all_correct = False

    print("Successo -> Match tra gli hash calcolati." if all_correct else "Errore -> Mismatch tra gli hash calcolati.")

if __name__ == "__main__":
    main()