# SM90_H100_NVL

NVIDIA H100 NVL derived from [`SM90_H100`](../SM90_H100/gpgpusim.config):
132 SMs, 94 GiB HBM3, 6016-bit bus, 50 MiB reported L2, boost 1785 MHz,
memory clock 2619 MHz.

Timing models 94 memory channels (188 L2 slices, 58.75 MiB) for a
3.94 TB/s modeled peak, with the 94-channel address-mapping policy borrowed
from SM90_H200. Core/L2 timing is retained from H100 SXM. Provisional: no
NVL-specific timing calibration and no cluster skyline claimed.
