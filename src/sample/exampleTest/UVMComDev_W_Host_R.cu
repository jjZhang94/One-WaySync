#include <stdio.h>

#define TPB 64

//This code is used for a chunk of memory written only by the device and accessed for the host.

__global__ void writeNumber(char* dataPtr)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx%32 == 0)
    {
        char* tmp = dataPtr + idx * TPB;
        *((int*)tmp) = 14;
    }
    for(int i=0; i<99999; i++)
    {
        int cc=0;
        for(int m=0; m<9999; m++)
        {
            if((i%m)== 0)
            {
                cc++;
            }
        }
    }
}


int main()
{
    int currentDeviceID;
    cudaGetDevice(&currentDeviceID);
    printf("current ID %d\n", currentDeviceID);
    char *dataPtr;
    size_t dataSize = 64 * TPB;
    cudaMallocManaged(&dataPtr, dataSize*sizeof(char));
    cudaMemAdvise(dataPtr, dataSize, cudaMemAdviseSetReadMostly, cudaCpuDeviceId);
    cudaMemAdvise(dataPtr, dataSize, cudaMemAdviseSetPreferredLocation, currentDeviceID);
    cudaMemAdvise(dataPtr, dataSize, cudaMemAdviseSetAccessedBy, cudaCpuDeviceId);
    printf("current address %p\n", dataPtr);
    writeNumber<<<1, 64>>>(dataPtr);
    int cc = 0;
    while(1)
    {
        int a1 = *((int*)dataPtr);
        int a2 = *((int*)(dataPtr + 32 * TPB));
        printf("count: %d, data1:%d, data2:%d \n", cc, a1, a2);
        if(a1 == 14 && a2 == 14) break;
        cc++;
    }
    return 0;
}