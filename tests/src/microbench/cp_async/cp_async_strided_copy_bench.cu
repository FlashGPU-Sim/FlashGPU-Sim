// Independent cp.async row-stride probe; all CTAs write distinct outputs.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CHECK(x) do{cudaError_t e=(x);if(e!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(e));exit(2);}}while(0)
__global__ void strided(const uint4* input,float* out,unsigned long long* clocks,
                        int steps,int stride_words,int tiles){
  extern __shared__ unsigned data[];
  unsigned dst=(unsigned)__cvta_generic_to_shared(data)+threadIdx.x*16;
  int tile=blockIdx.x%tiles;
  unsigned long long start=clock64();
  for(int i=0;i<steps;++i){
    #pragma unroll
    for(int j=0;j<3;++j){
      const uint4* src=input+((tile*3+j)*32+threadIdx.x/4)*stride_words+threadIdx.x%4;
      unsigned d=dst+j*2048;
      asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(d),"l"(src):"memory");
    }
    asm volatile("cp.async.commit_group;cp.async.wait_group 0;":::"memory");
  }
  unsigned long long end=clock64();
  out[blockIdx.x*128+threadIdx.x]=data[threadIdx.x*4];
  if(threadIdx.x%32==0)clocks[blockIdx.x*4+threadIdx.x/32]=end-start;
}
int main(int argc,char**argv){
  if(argc!=9)return 1;
  int steps=atoi(argv[2]),blocks=atoi(argv[5]),stride=atoi(argv[6]),tiles=atoi(argv[7]),samples=atoi(argv[8]);
  if(steps<1||blocks<1||stride<64||stride%16||tiles<1||samples<1)return 1;
  size_t words=size_t(tiles)*3*32*(stride/16);
  std::vector<uint4> host(words,make_uint4(7,7,7,7));uint4 *input;float *output;unsigned long long *clocks;
  CHECK(cudaMalloc(&input,words*16));CHECK(cudaMemcpy(input,host.data(),words*16,cudaMemcpyHostToDevice));
  CHECK(cudaMalloc(&output,blocks*128*sizeof(float)));CHECK(cudaMalloc(&clocks,blocks*4*sizeof(unsigned long long)));
  std::vector<float> out(blocks*128);std::vector<unsigned long long> ts(blocks*4);
  for(int s=0;s<samples;++s){
    strided<<<blocks,128,6144>>>(input,output,clocks,steps,stride/16,tiles);
    CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(out.data(),output,out.size()*sizeof(float),cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(ts.data(),clocks,ts.size()*sizeof(ts[0]),cudaMemcpyDeviceToHost));
    for(float v:out)if(v!=7){fprintf(stderr,"bad copy %g\n",v);return 3;}
    std::sort(ts.begin(),ts.end());
    printf("PROBE,4,%d,1,4,%d,%d,%d,%d,%llu,%llu,%llu,%g\n",steps,blocks,stride,tiles,s,ts.front(),ts[ts.size()/2],ts.back(),out[0]);
  }
  CHECK(cudaFree(input));CHECK(cudaFree(output));CHECK(cudaFree(clocks));
}
