/* PCIe H2D/D2H bandwidth bench - pinned memory, 1 GiB */
#include <cstdio>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){printf("ERR %s @%d\n",cudaGetErrorString(e),__LINE__);return 1;} } while(0)

int main() {
    size_t N = 1ull<<30; /* 1 GiB */
    float *h=nullptr, *d=nullptr;
    CK(cudaHostAlloc((void**)&h, N, cudaHostAllocDefault));
    CK(cudaMalloc((void**)&d, N));
    for (size_t i=0;i<N/sizeof(float);i++) h[i]=(float)(i&1023);
    CK(cudaDeviceSynchronize());

    cudaEvent_t a,b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));

    int dev; CK(cudaGetDevice(&dev));
    int pciGen=0,pciW=0,pciGenMax=0,pciWMax=0,lnk=0;
    cudaDeviceGetAttribute(&pciGen, cudaDevAttrPciBusId, dev); /* placeholder */
    int bus=0;
    cudaDeviceGetAttribute(&bus, cudaDevAttrPciBusId, dev);
    int dom=0;
    cudaDeviceGetAttribute(&dom, cudaDevAttrPciDomainId, dev);
    printf("device %d  pci %04x:%02x  ", dev, dom, bus);
    /* runtime link speed via nvidia-smi is separate */
    int warp=0; cudaDeviceGetAttribute(&warp, cudaDevAttrClockRate, dev);
    printf("SM clock %.3f GHz\n", warp/1e6);

    /* warmup */
    CK(cudaMemcpy(d,h,N,cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());

    double bestH=1e9, bestD=1e9;
    for (int it=0; it<5; it++) {
        CK(cudaEventRecord(a));
        CK(cudaMemcpyAsync(d,h,N,cudaMemcpyHostToDevice));
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms=0; CK(cudaEventElapsedTime(&ms,a,b));
        double gbs=(double)N/(ms*1e6);
        if (ms<bestH) bestH=ms;
        printf("H2D it%d: %8.2f ms  %7.3f GB/s\n", it, ms, gbs);

        CK(cudaEventRecord(a));
        CK(cudaMemcpyAsync(h,d,N,cudaMemcpyDeviceToHost));
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        CK(cudaEventElapsedTime(&ms,a,b));
        gbs=(double)N/(ms*1e6);
        if (ms<bestD) bestD=ms;
        printf("D2H it%d: %8.2f ms  %7.3f GB/s\n", it, ms, gbs);
    }
    printf("\nBEST H2D %.2f ms = %.3f GB/s (1 GiB)\n", bestH, (double)N/(bestH*1e6));
    printf("BEST D2H %.2f ms = %.3f GB/s (1 GiB)\n", bestD, (double)N/(bestD*1e6));
    printf("projected 737 MB f16 upload: %.0f ms\n", (737.0/1024.0)*bestH);
    return 0;
}
