/* test_q35_kv.c — dump only KV header from Qwen3.5-0.8B GGUF */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

static void *platform_mmap(const char *path, size_t *size, int *fd) {
#ifdef _WIN32
    HANDLE hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hFile == INVALID_HANDLE_VALUE) return NULL;
    LARGE_INTEGER sz;
    GetFileSizeEx(hFile, &sz);
    *size = (size_t)sz.QuadPart;
    HANDLE hMap = CreateFileMapping(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hMap) { CloseHandle(hFile); return NULL; }
    void *p = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(hMap);
    *fd = (int)(uintptr_t)hFile;
    return p;
#else
    int f = open(path, O_RDONLY);
    if (f < 0) return NULL;
    struct stat st; fstat(f, &st);
    *size = (size_t)st.st_size;
    void *p = mmap(NULL, *size, PROT_READ, MAP_PRIVATE, f, 0);
    if (p == MAP_FAILED) { close(f); return NULL; }
    *fd = f;
    return p;
#endif
}

static char *read_str(const uint8_t *d, uint64_t *pos, uint64_t sz) {
    if (*pos + 8 > sz) return NULL;
    uint64_t len = *(uint64_t*)(d+*pos); *pos += 8;
    if (*pos + len > sz) return NULL;
    char *s = (char*)malloc(len+1); memcpy(s, d+*pos, len); s[len] = 0; *pos += len;
    return s;
}

int main(int argc, char **argv) {
    const char *path = "E:/WuBuMM/weights/Qwen3.5-0.8B/Qwen3.5-0.8B-Q5_K_M.gguf";
    size_t sz; int fd;
    void *p = platform_mmap(path, &sz, &fd);
    if (!p) { printf("FAIL mmap\n"); return 1; }
    
    uint8_t *d = (uint8_t*)p;
    uint64_t pos = 0;
    
    uint32_t magic = *(uint32_t*)(d+pos); pos += 4;
    uint32_t version = *(uint32_t*)(d+pos); pos += 4;
    uint64_t n_tensors = *(uint64_t*)(d+pos); pos += 8;
    uint64_t n_kv = *(uint64_t*)(d+pos); pos += 8;
    
    printf("magic=0x%0X version=%u n_tensors=%lu n_kv=%lu\n", magic, version, (unsigned long)n_tensors, (unsigned long)n_kv);
    
    for (uint64_t i = 0; i < n_kv; i++) {
        char *key = read_str(d, &pos, sz);
        if (!key) { printf("FAIL key %lu\n", (unsigned long)i); break; }
        if (pos + 1 > sz) break;
        uint8_t vt = d[pos++];
        
        printf("[%lu] key=%s vt=%u @ pos=%lu\n", (unsigned long)i, key, vt, (unsigned long)pos);
        
        /* Skip value based on type */
        switch (vt) {
            case 0: case 1: case 7: pos += 1; break;  /* UINT8, INT8, BOOL */
            case 2: case 3: pos += 2; break;           /* UINT16, INT16 */
            case 4: case 5: case 6: pos += 4; break;  /* UINT32, INT32, FLOAT32 */
            case 8: { 
                pos += 3;  /* skip padding to string length field */
                char *s = read_str(d, &pos, sz); 
                printf("    val=\"%s\"\n", s ? s : "(null)"); 
                free(s); 
                break; 
            }
            case 11: pos += 8; break;                  /* INT64 */
            case 12: pos += 8; break;                  /* FLOAT64 */
            case 9: { /* ARRAY */
                uint8_t et = d[pos++];
                uint64_t cnt = *(uint64_t*)(d+pos); pos += 8;
                printf("    ARRAY: elem_type=%u count=%lu\n", et, (unsigned long)cnt);
                switch (et) {
                    case 0: case 1: case 7: pos += cnt; break;
                    case 2: case 3: pos += cnt*2; break;
                    case 4: case 5: case 6: pos += cnt*4; break;
                    case 11: case 12: pos += cnt*8; break;
                    case 8: for (uint64_t s=0;s<cnt;s++){char*sv=read_str(d,&pos,sz);printf("      \"%s\"\n",sv?sv:"(null)");free(sv);} break;
                    default: printf("    UNKNOWN ARRAY ELEM TYPE %u\n", et); i=n_kv; break;
                }
                break;
            }
            default:
                printf("    UNKNOWN TYPE %u at pos %lu — attempting skip\n", vt, (unsigned long)pos);
                /* Try to continue: skip 4 bytes and hope for the best */
                pos += 4;
                break;
        }
        free(key);
    }
    
    printf("After KV: pos=%lu (first tensor should start near here)\n", (unsigned long)pos);
    
    /* Try to read first tensor name */
    char *tname = read_str(d, &pos, sz);
    printf("First tensor: %s\n", tname ? tname : "(null)");
    free(tname);
    
    return 0;
}
