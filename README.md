# One-WaySync
**One-WaySync** is a one-way, host-centered collaborative memory management framework that embeds synchronization into a single interrupt-driven signaling mechanism. By consolidating synchronization into interrupt-based signaling, One-WaySync overlaps communication with GPU computation, reducing synchronization overhead and improving scalability for Unified Virtual Memory (UVM) workloads.

# Project Description  
This repository contains:  
- **Motivation evaluation code**: performance bottleneck analysis for existing host–device memory management.  
- **Source code**: the One-WaySync framework, including the modified UVM driver and GPU-side library.  
- **Experimental code**: implementations of experiments reported in the accompanying paper.  
- **Results**:  
  - Motivation and experimental results stored in **Excel** files.  
  - Partial results captured using **NVIDIA Nsight Systems**.  

The src framework consists of:  
- A modified **UVM driver** (`H-DKernel`)  
- A GPU-side library (`MMUOnCPU.hpp`)  
- User-level interfaces for host–device collaborative allocation

# Experimental Environment  
Experiments are conducted on the following platform:  

- **GPU**: NVIDIA RTX 4090 (24 GB DRAM)  
- **CPU**: Intel Core i9-14900KF (24 cores)  
- **OS**: Ubuntu 20.04  
- **CUDA**: 12.04  
- **Driver**: Open-GPU-Kernel 550

# How to Use  
## 1. Replace the NVIDIA UVM driver  
Compile the modified kernel under `H-DKernel`:  
```bash
make modules -j$(nproc)
```
Remove existing NVIDIA kernel modules:
```bash
sudo modprobe -r nvidia_drm
sudo modprobe -r nvidia_modeset
sudo modprobe -r nvidia_uvm
sudo modprobe -r nvidia
```

Install the One-WaySync driver:
```bash
make modules_install -j$(nproc)
```
## 2. Use the host–device collaborative allocation function
Call the allocation interface provided in MMUOnCPU.hpp:
```cpp
allocateSyncbyThr(allocateSizeSingle, ...);
```
The first parameter allocateSizeSingle specifies the allocation size.
Implementation details can be found in:
```text
src/evaluation/randomAllocationLarge.cu
```

## 3. Compilation Example
Compile CUDA code with:
```bash
nvcc -rdc=true XX MMUOnCPU.cu -lpthread
```
where XX is your CUDA source file.

## Notes
The modified UVM driver must be installed before running experiments, as One-WaySync relies on interrupt-driven synchronization integrated into the kernel.
