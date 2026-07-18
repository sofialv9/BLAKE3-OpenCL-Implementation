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
def run_gpu_pipeline(queue, prg, in_buf, out_buf, file_size, n_chunks, strategy):
    host_start = time.perf_counter()

    kernel_time = 0
    compress_kernel = cl.Kernel(prg, "compress_chunks")
    event_comp = compress_kernel(queue, (n_chunks,), None, in_buf, out_buf, np.uint32(n_chunks), np.uint64(file_size))
    event_comp.wait()
    kernel_time += (event_comp.profile.end - event_comp.profile.start) * 1e-6

    # Riduzione con branch differenti per ogni strategia
    if n_chunks == 1:
        final_buf = out_buf
    else:
        curr_in_buf, curr_out_buf = out_buf, in_buf
        current_nodes = n_chunks
        lws_val = 256

        while current_nodes > 1:
            next_nodes = (current_nodes + 1) // 2
            is_last_merge = 1 if next_nodes == 1 else 0

            if strategy == "sliding":
                reduce_kernel = cl.Kernel(prg, "reduce_sliding_window")

                # Nodi elaborati per finestra (= per work group)
                in_nodes = lws_val * 2
                out_nodes = (current_nodes + in_nodes - 1) // in_nodes
                
                # Calcolo dinamico del numero di wg basato sul numero di cu della GPU
                cu = queue.device.max_compute_units
                nwg = 8*cu
                # Se nwg è maggiore del numero di nodi in output attesi evita di lanciare gruppi in eccesso
                if nwg > out_nodes:
                    nwg = out_nodes
                # Altrimenti arrotonda nwg ad un multiplo di 16
                else:
                    nwg = ((nwg + 15) // 16) * 16

                gws, lws = (nwg * lws_val,), (lws_val,)
                lmem_arg = cl.LocalMemory(lws_val * 8 * 4) 
                
                # L'ultimo merge avviene solo quando rimane 1 nodo (la radice)
                is_last_merge_sliding = 1 if out_nodes == 1 else 0
                
                event_red = reduce_kernel(queue, gws, lws, curr_in_buf, curr_out_buf, np.uint32(current_nodes), np.uint32(is_last_merge_sliding), lmem_arg)
                
                current_nodes = out_nodes
            else:
                if strategy == "lmem":
                    reduce_kernel = cl.Kernel(prg, "reduce_lmem")
                    # Ogni wg elabora (2 * lws) nodi
                    nwg = (current_nodes + (2 * lws_val) - 1) // (2 * lws_val)
                    gws = (nwg * lws_val,)
                    lws = (lws_val,)
                    
                    # Ogni thread calcola un uint8
                    lmem_arg = cl.LocalMemory(lws_val * 8 * 4) 
                    
                    is_last_merge_lmem = 1 if nwg == 1 else 0
                    
                    event_red = reduce_kernel(queue, gws, lws, curr_in_buf, curr_out_buf, np.uint32(current_nodes), np.uint32(is_last_merge_lmem), lmem_arg)
                    
                    # Dopo la riduzione rimangono nwg nodi
                    current_nodes = nwg
                else:  # vectorized standard
                    reduce_kernel = cl.Kernel(prg, "reduce_vectorized")

                    event_red = reduce_kernel(queue, (next_nodes,), None, curr_in_buf, 
                    curr_out_buf, np.uint32(current_nodes), np.uint32(is_last_merge))

                    current_nodes = next_nodes

            event_red.wait()
            kernel_time += (event_red.profile.end - event_red.profile.start) * 1e-6
            curr_in_buf, curr_out_buf = curr_out_buf, curr_in_buf
            
        final_buf = curr_in_buf

    # Crea un array host locale per contenere solo l'hash (8 uint32)
    local_hash = np.empty(8, dtype=np.uint32)
    cl.enqueue_copy(queue, local_hash, final_buf)
    queue.finish()
    host_end = time.perf_counter()

    gpu_hash = local_hash.tobytes().hex()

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
    queue = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)

    if not os.path.exists(cl_filename):
        raise FileNotFoundError(f"Assicurati che il file '{cl_filename}' sia nella stessa directory.")
    with open(cl_filename, 'r') as f:
        prg = cl.Program(ctx, f.read()).build()

    n_chunks = (file_size + 1023) // 1024
    print(f"File di test pronto. Numero totale di chunk da elaborare: {n_chunks}")
    padded_size = ((file_size + 63) // 64) * 64

    #print(f"Memoria Globale GPU: {device.global_mem_size / (1024**3):.2f} GB")
    #print(f"Max Singola Allocazione: {device.max_mem_alloc_size / (1024**3):.2f} GB")

    # Buffer allocati nella VRAM della GPU (gestisce file fino a 9.92 GB nel mio caso)
    in_buf = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, size=padded_size)
    out_buf = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, size=n_chunks * 8 * 4)

    print("="*70 + "\n                 AVVIO BENCHMARK         \n" + "="*70)

    # Creazione di un buffer host con padding incluso
    host_input = np.zeros(padded_size, dtype=np.uint8)
    with open(filename, "rb") as f:
        f.readinto(host_input[:file_size])

    # BENCHMARK SU CPU
    print("Esecuzione BLAKE3 ufficiale (CPU)...")
    blake_start = time.perf_counter()
    expected_hash = blake3(host_input[:file_size]).hexdigest()
    blake_end = time.perf_counter()
    blake_time = (blake_end - blake_start) * 1000

    # Primo invio dei dati alla GPU
    cl.enqueue_copy(queue, in_buf, host_input).wait()

    # BENCHMARK STRATEGIE SU GPU
    strategies = ["vectorized", "lmem", "sliding"]
    results = {}

    for idx, strat in enumerate(strategies, start=2):
        print(f"[{idx}/4] Esecuzione Custom GPU ({strat})...")
        k_array, tot_array = [], []
        
        for _ in range(5):
            cl.enqueue_copy(queue, in_buf, host_input).wait()
            res_hash, k_time, tot_time = run_gpu_pipeline(queue, prg, in_buf, out_buf, file_size, n_chunks, strat)
            k_array.append(k_time)
            tot_array.append(tot_time)
        k_time = np.mean(k_array)
        tot_time = np.mean(tot_array)

        results[strat] = {"hash": res_hash, "k_time": k_time, "tot_time": tot_time}

    if os.path.exists(filename):
        os.remove(filename)

    # STAMPA FINALE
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