/*
 * maestro_submit.c — Submit a Maestro short film job via the REST API.
 *
 * Usage: maestro_submit.exe <api_key> <audio_url> <prompt> [duration] [style]
 *
 * Example:
 *   maestro_submit.exe "sk-xxx" "https://example.com/track.mp3" "A cyberpunk noir short film about a detective who falls for an AI" 30 cinematic
 *
 * Outputs the task_id on success.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include <wininet.h>

#pragma comment(lib, "wininet.lib")

static int http_post(const char *url, const char *headers, const char *body,
                     char *response, size_t resp_size) {
    HINTERNET hInternet = InternetOpenA("MaestroSubmit/1.0",
        INTERNET_OPEN_TYPE_PRECONFIG, NULL, NULL, 0);
    if (!hInternet) return -1;

    // Parse URL
    char host[256] = {0};
    char path[1024] = {0};
    int port = 443;
    BOOL use_ssl = FALSE;

    if (strncmp(url, "https://", 8) == 0) {
        use_ssl = TRUE;
        const char *p = url + 8;
        const char *slash = strchr(p, '/');
        if (slash) {
            size_t host_len = slash - p;
            strncpy(host, p, host_len);
            strcpy(path, slash);
        }
    }

    DWORD flags = INTERNET_FLAG_RELOAD | INTERNET_FLAG_NO_CACHE_WRITE;
    if (use_ssl) flags |= INTERNET_FLAG_SECURE;

    HINTERNET hConnect = InternetConnectA(hInternet, host, port, NULL, NULL,
        INTERNET_SERVICE_HTTP, 0, 0);
    if (!hConnect) { InternetCloseHandle(hInternet); return -1; }

    HINTERNET hRequest = HttpOpenRequestA(hConnect, "POST", path, NULL, NULL, NULL, flags, 0);
    if (!hRequest) { InternetCloseHandle(hConnect); InternetCloseHandle(hInternet); return -1; }

    BOOL sent = HttpSendRequestA(hRequest, headers, (DWORD)strlen(headers),
        (LPVOID)body, (DWORD)strlen(body));

    if (!sent) {
        InternetCloseHandle(hRequest);
        InternetCloseHandle(hConnect);
        InternetCloseHandle(hInternet);
        return -1;
    }

    DWORD bytes_read = 0;
    InternetReadFile(hRequest, response, (DWORD)resp_size - 1, &bytes_read);
    response[bytes_read] = '\0';

    InternetCloseHandle(hRequest);
    InternetCloseHandle(hConnect);
    InternetCloseHandle(hInternet);

    return 0;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <api_key> <audio_url> <prompt> [duration] [style]\n", argv[0]);
        return 1;
    }

    const char *api_key = argv[1];
    const char *audio_url = argv[2];
    const char *prompt = argv[3];
    int duration = argc > 4 ? atoi(argv[4]) : 30;
    const char *style = argc > 5 ? argv[5] : "cinematic";

    /* Build JSON body */
    char body[4096];
    snprintf(body, sizeof(body),
        "{"
        "\"prompt\":\"%s\","
        "\"duration\":%d,"
        "\"aspect\":\"9:16\","
        "\"quality\":\"pro\","
        "\"scenario\":\"drama\","
        "\"style\":\"%s\","
        "\"voice\":\"auto\","
        "\"langs\":[\"en\"],"
        "\"file_urls\":[\"%s\"]"
        "}",
        prompt, duration, style, audio_url);

    /* Build headers */
    char headers[1024];
    snprintf(headers, sizeof(headers),
        "accept: application/json\r\n"
        "authorization: Bearer %s\r\n"
        "content-type: application/json\r\n",
        api_key);

    char response[8192];
    printf("Submitting Maestro job...\n");
    printf("Prompt: %s\n", prompt);
    printf("Audio: %s\n", audio_url);
    printf("Duration: %ds, Style: %s\n", duration, style);

    int rc = http_post("https://api.acedata.cloud/maestro/videos", headers, body,
                       response, sizeof(response));

    if (rc < 0) {
        fprintf(stderr, "HTTP request failed\n");
        return 1;
    }

    printf("\nResponse:\n%s\n", response);

    /* Extract task_id from JSON */
    char *task_id_start = strstr(response, "\"task_id\":\"");
    if (task_id_start) {
        task_id_start += 11; /* skip "task_id":" */
        char *task_id_end = strchr(task_id_start, '"');
        if (task_id_end) {
            *task_id_end = '\0';
            printf("\nTASK_ID: %s\n", task_id_start);
            printf("Poll with: curl -X POST https://api.acedata.cloud/maestro/tasks -H \"authorization: Bearer %s\" -H \"content-type: application/json\" -d \"{\\\"id\\\":\\\"%s\\\"}\"\n",
                   api_key, task_id_start);
        }
    }

    return 0;
}
