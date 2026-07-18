# BLAKE3-OpenCL-Implementation
Implementazione in OpenCL dell'algoritmo di hashing BLAKE3.
Questo progetto è stato realizzato per il corso di GPGPU.

I codici realizzati sono divisi in base ai diversi "step" dell'implementazione (descritti ampiamente nella relazione *report.pdf*):
- Prima implementazione: compressione scalare dei nodi foglia su GPU, compressione dei nodi genitori e riduzione scalari su CPU.
- Seconda implementazione: compressione vettorizzata dei nodi foglia su GPU, compressione dei nodi genitori e riduzione vettorizzate (NumPy) su CPU. Per la compressione su GPU sono stati realizzati 3 diversi kernel (con uint4, uint16 e uint8).
- Terza implementazione: compressione e riduzione vettorizzate su GPU.
- Quarta implementazione: compressione e riduzione con local memory e con tecnica *sliding window* su GPU.

Nell'implementazione definitiva è stata aggiunta la tecnica dello streaming lato host per permettere l'elaborazione di file di grandi dimensioni (in particolare, di dimensioni maggiori rispetto alla VRAM e alla RAM).

Attraverso l'esecuzione di benchmark è stato possibile confrontare le prestazioni dei codici realizzati con quelle della funzione ufficiale: l'implementazione definitiva su GPU ottiene prestazioni migliori della funzione blake3() già a partire da file di dimensioni pari a 20 MB, fino ad arrivare ad uno speedup 10x per file di 10 GB.
Lo speedup aumenta all'aumentare della dimensione del file in input, mostrando le capacità di calcolo parallelo della GPU.
