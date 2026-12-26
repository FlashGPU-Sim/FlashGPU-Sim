# SM90_H100_PCIE

NVIDIA H100 PCIe derived from [`SM90_H100`](../SM90_H100/gpgpusim.config):
114 SMs, 80 GiB HBM2e, 5120-bit bus, 50 MiB L2, boost 1755 MHz, memory
clock 1593 MHz.

The modeled DRAM clock is 1593 MHz (2.04 TB/s peak); SM count is 114.
Core/L2 timing is retained from H100 SXM. Provisional: no PCIe-specific
timing calibration and no cluster skyline claimed.
