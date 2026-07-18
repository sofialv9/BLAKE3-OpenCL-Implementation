import sys
import pyopencl as cl
import numpy as np
import os
import time
from blake3 import blake3

np.seterr(over='ignore')

IV = np.array([
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
], dtype=np.uint32)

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

    in_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.ALLOC_HOST_PTR, size=file_size)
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

    out_buf = cl.Buffer(ctx, mf.WRITE_ONLY | mf.ALLOC_HOST_PTR, size=n_chunks * 8 * 4)

    # Esecuzione compressione + riduzione su GPU
    gpu_start = time.perf_counter()
    
    # Lancio del kernel di compressione iniziale dei chunk 
    print("Lancio del kernel di compressione parallela dei chunk su GPU...")
    event_comp = prg.compress_chunks(queue, (n_chunks,), None, in_buf, out_buf, np.uint32(n_chunks), np.uint32(file_size))
    event_comp.wait()
    
    kernel_time = (event_comp.profile.end - event_comp.profile.start) * 1e-6

    print("Inizio riduzione ad albero binario su GPU...")
    if n_chunks == 1:
        final_buf = out_buf
    else: 
        current_in_buf = out_buf
        current_out_buf = in_buf
        current_nodes = n_chunks
        
        reduce_kernel = cl.Kernel(prg, "reduce_level")
        # Ciclo di riduzione ad albero
        while current_nodes > 1:
            next_nodes = (current_nodes + 1) // 2
            is_last_merge = 1 if next_nodes == 1 else 0
            
            event_red = reduce_kernel(queue, (next_nodes,), None,current_in_buf, current_out_buf, np.uint32(current_nodes), np.uint32(is_last_merge))
            event_red.wait()
            
            kernel_time += (event_red.profile.end - event_red.profile.start) * 1e-6
            
            # ping-pong dei buffer
            current_in_buf, current_out_buf = current_out_buf, current_in_buf
            current_nodes = next_nodes
            
        final_buf = current_in_buf

    out_mapped, map_out_event = cl.enqueue_map_buffer(queue, final_buf, cl.map_flags.READ, 0, (8,), np.uint32)
    map_out_event.wait()

    gpu_end = time.perf_counter()
    gpu_time = (gpu_end - gpu_start) * 1000

    with out_mapped.base:
        gpu_hash = out_mapped.tobytes().hex()

    print("\n--- PERFORMANCE & BENCHMARK ---")
    print(f"Esecuzione Kernel (GPU):          {kernel_time:.4f} ms")
    print(f"Pipeline Totale (GPU + CPU):  {gpu_time:.4f} ms")
    print(f"Blake3 ufficiale (CPU):    {blake_time:.4f} ms")

    print(f"\n--- CONFRONTO RISULTATI ---\nAtteso: {expected_hash}\nOttenuto: {gpu_hash}")
    print("Successo -> Match tra gli hash calcolati." if gpu_hash == expected_hash else "Errore -> Mismatch tra gli hash calcolati.")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(f"Uso: python {sys.argv[0]} <file_kernel.cl> <dimensione_file_byte>")
        sys.exit(1)
    main(sys.argv[1], int(sys.argv[2]))