#include <stdio.h>
#include <windows.h>
int main() {
    const char* path = "D:/1aivoice/WuBuMM/models/Kijai-H3/cached_f32/blocks_0_attn_qkv_proj_weight.bin";
    HANDLE hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hFile == INVALID_HANDLE_VALUE) {
        printf("CreateFile failed, error=%lu\n", GetLastError());
        return 1;
    }
    printf("CreateFile OK! Size=%lu\n", GetFileSize(hFile, NULL));
    CloseHandle(hFile);
    return 0;
}
