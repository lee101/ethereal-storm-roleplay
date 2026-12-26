#include "storm.h"
#include <math.h>
#include <string.h>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

static float readf(const uint8_t *p) {
    float f;
    memcpy(&f,p,sizeof f);
    return f;
}

/* Widths are multiples of 16. Products and their sums fit int32. */
static int dot(const int8_t *a, const int8_t *b, int n) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    int32x4_t s = vdupq_n_s32(0);
    for (int i=0; i<n; i+=16) {
        int8x16_t x=vld1q_s8(a+i), y=vld1q_s8(b+i);
#ifdef __ARM_FEATURE_DOTPROD
        s=vdotq_s32(s,x,y);
#else
        s=vpadalq_s16(s,vmull_s8(vget_low_s8(x),vget_low_s8(y)));
        s=vpadalq_s16(s,vmull_high_s8(x,y));
#endif
    }
    return vaddvq_s32(s);
#elif defined(__SSE2__)
    __m128i s=_mm_setzero_si128(), z=s;
    for(int i=0;i<n;i+=16) {
        __m128i x=_mm_loadu_si128((const __m128i*)(a+i)), y=_mm_loadu_si128((const __m128i*)(b+i));
        __m128i u=_mm_cmpgt_epi8(z,x), v=_mm_cmpgt_epi8(z,y);
        s=_mm_add_epi32(s,_mm_madd_epi16(_mm_unpacklo_epi8(x,u),_mm_unpacklo_epi8(y,v)));
        s=_mm_add_epi32(s,_mm_madd_epi16(_mm_unpackhi_epi8(x,u),_mm_unpackhi_epi8(y,v)));
    }
    s=_mm_add_epi32(s,_mm_srli_si128(s,8));
    return _mm_cvtsi128_si32(_mm_add_epi32(s,_mm_srli_si128(s,4)));
#else
    int sum=0;
    for(int i=0;i<n;i++) sum+=a[i]*b[i];
    return sum;
#endif
}

static const uint8_t *dense(const uint8_t *p,float *x,int n,int rows,int take,int relu) {
    const int8_t *w=(const int8_t*)(p+4*rows);
    const uint8_t *bias=(const uint8_t*)(w+n*rows);
    int8_t q[ESR_MAX_WIDTH];
    float peak=1e-10f;
    for(int i=0;i<n;i++) peak=fmaxf(peak,fabsf(x[i]));
    float scale=peak/127.f;
    for(int i=0;i<n;i++) q[i]=(int8_t)lrintf(x[i]/scale);
    for(int i=0;i<take;i++) {
        float y=dot(q,w+n*i,n)*scale*readf(p+4*i)+readf(bias+4*i);
        x[i]=relu ? fmaxf(0,y) : y;
    }
    return bias+4*rows;
}

int esr_logits(const void *weights,size_t bytes,const uint16_t tokens[12],float *out,int count) {
    if(!weights || !tokens || !out || bytes<8 || count<1 || count>ESR_VOCAB ||
       memcmp(weights,"ESR2",4)) return -1;
    uint32_t h;
    memcpy(&h,(const uint8_t*)weights+4,sizeof h);
    if(h<16 || h>ESR_MAX_WIDTH || h%16 ||
       bytes!=8+1280*132+h*(1536+8)+h*(h+8)+1280*(h+8)) return -1;
    const uint8_t *p=(const uint8_t*)weights+8;
    const int8_t *e=(const int8_t*)(p+4*ESR_VOCAB);
    float x[ESR_MAX_WIDTH];
    for(int i=0;i<12;i++) {
        int id=tokens[i];
        if(id>=ESR_VOCAB) return -1;
        float s=readf(p+4*id);
        for(int j=0;j<128;j++) x[i*128+j]=s*e[id*128+j];
    }
    p=(const uint8_t*)(e+128*ESR_VOCAB);
    p=dense(p,x,1536,h,h,1);
    p=dense(p,x,h,h,h,1);
    dense(p,x,h,ESR_VOCAB,count,0);
    memcpy(out,x,sizeof(float)*count);
    return 0;
}

#if defined(__linux__) || defined(_WIN32)
#ifdef _WIN32
#include <windows.h>
#define OPEN(n) LoadLibraryExA(n,NULL,LOAD_LIBRARY_SEARCH_SYSTEM32)
#define SYM GetProcAddress
#define CLOSE FreeLibrary
#define CUDA "nvcuda.dll"
#define HIP "amdhip64.dll"
#else
#include <dlfcn.h>
#define OPEN(n) dlopen(n,RTLD_LOCAL|RTLD_LAZY)
#define SYM dlsym
#define CLOSE dlclose
#define CUDA "libcuda.so.1"
#define HIP "libamdhip64.so"
#endif
static int probe(const char *lib,const char *init,const char *count) {
    void *h=OPEN(lib);
    if(!h) return 0;
    int (*start)(unsigned)=(int(*)(unsigned))SYM(h,init);
    int (*devices)(int*)=(int(*)(int*))SYM(h,count);
    int n=0;
    int ok=start && devices && !start(0) && !devices(&n) && n>0;
    CLOSE(h);
    return ok;
}
int esr_devices(void) {
    return probe(CUDA,"cuInit","cuDeviceGetCount") | (probe(HIP,"hipInit","hipGetDeviceCount")<<1);
}
#else
int esr_devices(void) { return 0; }
#endif
