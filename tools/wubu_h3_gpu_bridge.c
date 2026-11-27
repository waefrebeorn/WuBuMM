/* wubu_h3_gpu_bridge.c — Persistent H3 GPU generation bridge */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_PROMPT 512
#define MAX_LINE 2048

int main(int argc, char *argv[]) {
    char line[MAX_LINE];
    char prompt[MAX_PROMPT];
    char resolution[32];
    int steps, frames, duration, fps;
    
    fprintf(stderr, "[H3 GPU Bridge] Ready.\n");
    
    while (fgets(line, sizeof(line), stdin)) {
        line[strcspn(line, "\r\n")] = 0;
        if (strlen(line) == 0) continue;
        
        prompt[0] = 0;
        strcpy(resolution, "720x480");
        steps = 4; frames = 49; duration = 5; fps = 24;
        
        /* Parse: PROMPT|RES|STEPS|FRAMES|DUR|FPS */
        char *rest = line;
        char *tok = strtok(rest, "|");
        if (tok) { strncpy(prompt, tok, MAX_PROMPT-1); prompt[MAX_PROMPT-1]=0; }
        
        tok = strtok(NULL, "|");
        if (tok) { strncpy(resolution, tok, 31); resolution[31]=0; }
        
        tok = strtok(NULL, "|");
        if (tok) steps = atoi(tok);
        
        tok = strtok(NULL, "|");
        if (tok) frames = atoi(tok);
        
        tok = strtok(NULL, "|");
        if (tok) duration = atoi(tok);
        
        tok = strtok(NULL, "|");
        if (tok) fps = atoi(tok);
        
        fprintf(stderr, "[H3 GPU Bridge] %s (%s, %d steps, %d frames)\n",
                prompt, resolution, steps, frames);
        
        /* Write Python script to temp file */
        FILE *f = fopen("D:/code/Wan2GP/_bridge_job.py", "w");
        if (!f) { printf("ERR|tempfile|0\n"); fflush(stdout); continue; }
        
        fprintf(f, "import sys, time\n");
        fprintf(f, "sys.path.insert(0, 'D:/code/Wan2GP')\n");
        fprintf(f, "from shared.api import init\n");
        fprintf(f, "from pathlib import Path\n");
        fprintf(f, "session = init(root=Path('D:/code/Wan2GP'), cli_args=['--attention','sdpa','--profile','4'], console_output=False)\n");
        fprintf(f, "settings = {\n");
        fprintf(f, "  'model_type': 'minimax_h3_fl2va_pruned',\n");
        fprintf(f, "  'prompt': '''%s''',\n", prompt);
        fprintf(f, "  'resolution': '%s',\n", resolution);
        fprintf(f, "  'num_inference_steps': %d,\n", steps);
        fprintf(f, "  'video_length': %d,\n", frames);
        fprintf(f, "  'duration_seconds': %d,\n", duration);
        fprintf(f, "  'force_fps': %d,\n", fps);
        fprintf(f, "}\n");
        fprintf(f, "t0 = time.time()\n");
        fprintf(f, "job = session.submit_task(settings)\n");
        fprintf(f, "result = job.result()\n");
        fprintf(f, "dt = time.time() - t0\n");
        fprintf(f, "if result.success and result.generated_files:\n");
        fprintf(f, "    print(f'OK|{result.generated_files[0]}|{dt:.1f}')\n");
        fprintf(f, "else:\n");
        fprintf(f, "    print(f'ERR|failed|0')\n");
        fclose(f);
        
        /* Execute */
        clock_t start = clock();
        int ret = system("D:/code/Wan2GP/.venv_win/Scripts/python.exe D:/code/Wan2GP/_bridge_job.py > D:/code/Wan2GP/_bridge_result.txt 2>/dev/null");
        double elapsed = (double)(clock() - start) / CLOCKS_PER_SEC;
        
        /* Read result */
        FILE *rf = fopen("D:/code/Wan2GP/_bridge_result.txt", "r");
        if (rf) {
            char result[MAX_LINE] = {0};
            if (fgets(result, sizeof(result), rf)) {
                result[strcspn(result, "\r\n")] = 0;
                printf("%s|C%.1f\n", result, elapsed);
            } else {
                printf("ERR|empty|C%.1f\n", elapsed);
            }
            fclose(rf);
        } else {
            printf("ERR|noresult|C%.1f\n", elapsed);
        }
        fflush(stdout);
        
        fprintf(stderr, "[H3 GPU Bridge] Done %.1fs\n", elapsed);
    }
    return 0;
}
