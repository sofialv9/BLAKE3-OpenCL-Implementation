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

def run_gpu_pipeline(queues, prg, dev_in_bufs, mm_view, out_buf, reduce_buf, file_size, n_chunks):
    host_start = time.perf_counter()
    
    section_size = dev_in_bufs[0].size
    n_sections = int(np.ceil(file_size / section_size))
    chunks_per_section = section_size // 1024
    
    compress_kernel = cl.Kernel(prg, "compress_chunks")
    
    kernel_events = []
    reduction_events = []
    copy_events = []
    
    # Allocazione statica della sezione con padding al di fuori del ciclo
    padded_section = np.zeros(section_size, dtype=np.uint8)
    
    # STREAMING E COMPRESSIONE
    for s in range(n_sections):
        side = s % 2
        q = queues[side]
        in_buf = dev_in_bufs[side]
        
        start_byte = s * section_size
        end_byte = min(start_byte + section_size, file_size)
        section_bytes = end_byte - start_byte
        section_chunks = int(np.ceil(section_bytes / 1024))
        section = mm_view[start_byte:end_byte]
        
        bytes_to_copy = section_chunks * 1024
        if section_bytes < bytes_to_copy:
            padded_section[:section_bytes] = section
            padded_section[section_bytes:bytes_to_copy] = 0
            copy_ev = cl.enqueue_copy(q, in_buf, padded_section[:bytes_to_copy], is_blocking=False)
        else:
            copy_ev = cl.enqueue_copy(q, in_buf, section, is_blocking=False)
        copy_events.append(copy_ev)
        
        chunk_offset = s * chunks_per_section
        is_last_section = 1 if s == n_sections - 1 else 0
        
        ev = compress_kernel(q, (section_chunks,), None, in_buf, out_buf, np.uint32(section_chunks), np.uint64(file_size), np.uint64(start_byte), np.uint32(is_last_section), np.uint64(chunk_offset), wait_for=[copy_ev])
        kernel_events.append(ev)
        
    reduction_wait_list = kernel_events

    # RIDUZIONE AD ALBERO
    q_red = queues[0] 
    if n_chunks == 1:
        final_buf = out_buf
    else:
        curr_in_buf, curr_out_buf = out_buf, reduce_buf
        current_nodes = n_chunks
        
        first_reduction = True
        while current_nodes > 1:
            wait_args = reduction_wait_list if first_reduction else None
            first_reduction = False
            
            lws = 128
            nwg = 64
            gws = nwg * lws
            next_nodes = (current_nodes + 255) // 256
            last_red = 1 if next_nodes == 1 else 0
            
            reduce_kernel = cl.Kernel(prg, "reduce_sliding_window")
            lmem_arg = cl.LocalMemory(lws * 32)
            ev = reduce_kernel(q_red, (gws,), (lws,), curr_in_buf, curr_out_buf, np.uint32(current_nodes), np.uint32(last_red), lmem_arg, wait_for=wait_args)
            current_nodes = next_nodes
            reduction_events.append(ev)
            curr_in_buf, curr_out_buf = curr_out_buf, curr_in_buf
            
        final_buf = curr_in_buf

    # ESTRAZIONE RISULTATO
    hash_buffer = np.empty(8, dtype=np.uint32)
    cl.enqueue_copy(q_red, hash_buffer, final_buf, src_offset=0, is_blocking=True)
    
    host_end = time.perf_counter()
    gpu_hash = hash_buffer.tobytes().hex()
    
    # Calcolo dei tempi dei kernel
    kernel_time = 0
    for ev in kernel_events:
        kernel_time += (ev.profile.end - ev.profile.start) * 1e-6
    for ev in reduction_events:
        kernel_time += (ev.profile.end - ev.profile.start) * 1e-6
        
    return gpu_hash, kernel_time, (host_end - host_start) * 1000

def main():
    if len(sys.argv) < 3:
        print(f"Uso: python {sys.argv[0]} <file_kernel.cl> <file_name_or_dim> [section_size (MB)]")
        sys.exit(1)
    
    cl_filename, input_file = sys.argv[1], sys.argv[2]
    section_size = int(sys.argv[3]) if len(sys.argv) == 4 else 128

    is_temporary_file = False
    # Controlla se l'argomento è un file esistente sul disco
    if os.path.exists(input_file) and os.path.isfile(input_file):
        filename = input_file
        file_size = os.path.getsize(filename)
        print(f"Uso file esistente: '{filename}' ({file_size / (1024*1024):.2f} MB)")
    # Altrimenti alloca un file temporaneo della dimensione indicata
    else:
        file_size = int(input_file) * (1024 ** 2)
        filename = "input_test.bin"
        create_dummy_file(filename, file_size)
        is_temporary_file = True

    platforms = cl.get_platforms()
    if not platforms: return
    device = platforms[0].get_devices()[0]
    ctx = cl.Context([device])

    if not os.path.exists(cl_filename):
        raise FileNotFoundError(f"File '{cl_filename}' non trovato.")
    with open(cl_filename, 'r') as f:
        prg = cl.Program(ctx, f.read()).build()

    n_chunks = (file_size + 1023) // 1024
    print(f"Chunk totali da elaborare: {n_chunks}")

    queue0 = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
    queue1 = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
    queues = [queue0, queue1]

    section_size = section_size * 1024 * 1024 
    
    dev_in_bufs = [cl.Buffer(ctx, cl.mem_flags.READ_ONLY, size=section_size), cl.Buffer(ctx, cl.mem_flags.READ_ONLY, size=section_size)]
    
    out_buf = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, size=n_chunks * 32)
    reduce_buf = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, size=n_chunks * 32)

    open_flags = os.O_RDONLY
    if hasattr(os, "O_SEQUENTIAL"):  # Windows
        open_flags |= os.O_SEQUENTIAL
        
    fd = os.open(filename, open_flags)
    mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)

    if hasattr(mm, "madvise"): # Linux / MacOS
        mm.madvise(mmap.MADV_SEQUENTIAL)

    mm_view = np.frombuffer(mm, dtype=np.uint8)

    #  BENCHMARK CPU 
    print("Esecuzione BLAKE3 ufficiale...")
    blake_start = time.perf_counter()
    hasher = blake3()
    hasher.update(mm_view)
    expected_hash = hasher.hexdigest()
    blake_end = time.perf_counter()
    blake_time = (blake_end - blake_start) * 1000

    # BENCHMARK GPU
    print(f"Esecuzione GPU (Sliding Window) ...")
    k_array, tot_array = [], []
    for _ in range(5):
        gpu_hash, k_time, tot_time = run_gpu_pipeline(queues, prg, dev_in_bufs, mm_view, out_buf, reduce_buf, file_size, n_chunks)
        k_array.append(k_time)
        tot_array.append(tot_time)
            
    k_time = np.mean(k_array)
    tot_time = np.mean(tot_array)

    del mm_view 
    mm.close()
    os.close(fd)

    if is_temporary_file and os.path.exists(filename):
        os.remove(filename)

    # STAMPA RISULTATI
    size_gb = file_size / (1024 * 1024 * 1024)
    print("\n" + "="*75 + f"\n{'STRATEGIA':<32} | {'TEMPO (ms)':<15} | {'BANDA (GB/s)':<18}\n" + "-"*75)
    print(f"{'Blake3 Ufficiale (CPU)':<32} | {blake_time:>12.4f} ms | {size_gb / (blake_time / 1000.0):>13.4f} GB/s")
    k_time_str = f"{k_time:.4f} ms"
    k_band_str = f"{size_gb / (k_time / 1000.0):.4f} GB/s"
    print(f"{"GPU Sliding Window (Kernel)":<32} | {k_time_str:>15} | {k_band_str:>18}")
    tot_time_str = f"{tot_time:.4f} ms"
    tot_band_str = f"{size_gb / (tot_time / 1000.0):.4f} GB/s"
    print(f"{"GPU Sliding Window (Pipeline)":<32} | {tot_time_str:>15} | {tot_band_str:>18}")

    print("="*75)

    print("\n--- VERIFICA HASH ---")
    print(f"Atteso (CPU):   {expected_hash}")
    print(f"Ottenuto (GPU): {gpu_hash}")
    print("Successo -> Match tra gli hash calcolati." if gpu_hash == expected_hash else "Errore -> Mismatch tra gli hash calcolati.")

if __name__ == "__main__":
    main()