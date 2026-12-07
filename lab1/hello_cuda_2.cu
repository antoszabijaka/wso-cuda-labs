#include <iostream>
#include <cuda_runtime_api.h>
#include <stdio.h>
using namespace std;

__global__ void kernel(int* array, int nElements);

int main()
{
    const int nElements = 4096;
    int cpu_array[nElements];
    cout<<"Hello world\n";
    for(int i = 0; i < nElements; i++)
    {
         cpu_array[i] = i;
    }
    
    int * gpu_array;
    cudaError_t status;

    status = cudaMalloc((void**)&gpu_array, sizeof(int) * nElements);
    if (status != cudaSuccess)
    {
        cout << cudaGetErrorString(status) << endl;
    }

    status = cudaFree(gpu_array);
    if (status != cudaSuccess)
    {
        cout << cudaGetErrorString(status) << endl;
    }
     
    status = cudaMemcpy(gpu_array, cpu_array, sizeof(int) * nElements, cudaMemcpyHostToDevice);
    if(status != cudaSuccess)
    {
         cout<<cudaGetErrorString(status)<<endl;
    }

    kernel<<<8, 64, 0>>>(gpu_array, nElements);
    
    status = cudaMemcpy(cpu_array, gpu_array, sizeof(int) * nElements, cudaMemcpyDeviceToHost);    

    for(int i = 0; i < 10; i++)
    {
         cout<<"indeks " << i << " wartosc " << cpu_array[i] << "\n";
    }
    cout<<"indeks 4095 wartosc "<< cpu_array[4095] << "\n";
}


__global__ void kernel(int* array, int nElements)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int step = gridDim.x * blockDim.x;
    for(; i < nElements; i+=step)
    {
         array[i] = 2 * array[i];
         if(i%32 == 0)
         {
             printf("Jestem wątkiem %d w bloku %d i=%d\n", threadIdx.x, blockIdx.x, i);
         }
    }
}
