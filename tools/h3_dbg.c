/* h3_dbg.c -- a minimal debugger in C11 for WuBuMM.
 *
 * Why this exists: this box has no cdb/windbg, and a crash here is 0xC0000409, which MSVC's
 * abort() and /GS both raise as a *fastfail*. Bash reports it as rc=127 or -1073740791 with no
 * diagnostic, ASan exits 3 with no report (it was a fastfail, not instrumented memory), and the
 * Windows Event Log only says "faulting module = our exe". None of that names a line.
 *
 * A debugger sees the exception BEFORE the process dies, with the full thread context. That is the
 * whole difference. So: CreateProcess under DEBUG_ONLY_THIS_PROCESS, wait for the first-chance
 * exception, walk the faulting thread's stack with dbghelp against our own PDB, print
 * module!function+offset [file:line].
 *
 * Usage:  h3_dbg.exe <exe> [args...]
 *         env vars pass through untouched (so H3_TIMING=1 etc. work).
 *
 * Exit:   0 if the child ran to completion, 1 if it faulted (stack printed on stderr).
 */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <dbghelp.h>
#include <psapi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma comment(lib, "dbghelp.lib")
#pragma comment(lib, "psapi.lib")

static HANDLE g_proc;
static int    g_faulted;
static int    g_mods_loaded;

static void build_cmdline(char *out, size_t cap, int argc, char **argv) {
    size_t used = 0; out[0] = 0;
    for (int i = 1; i < argc; i++) {
        size_t n = strlen(argv[i]);
        int need_quote = (strchr(argv[i], ' ') != NULL);
        size_t add = n + (need_quote ? 3 : 2);
        if (used + add + 1 > cap) break;
        if (need_quote) out[used++] = '"';
        memcpy(out + used, argv[i], n); used += n;
        if (need_quote) out[used++] = '"';
        if (i + 1 < argc) out[used++] = ' ';
        out[used] = 0;
    }
}

static void sym_init_defaults(void) {
    DWORD opts = SymGetOptions();
    opts |= SYMOPT_LOAD_LINES | SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS;
    opts |= SYMOPT_IGNORE_NT_SYMPATH;      /* never stall on a network symbol path */
    opts |= SYMOPT_FAIL_CRITICAL_ERRORS;   /* no modal "cannot load symbols" dialogs */
    SymSetOptions(opts);
}


/* Module enumeration: EnumerateLoadedModules64 needs the target stopped at a debug event and
 * quietly does nothing when called right after CreateProcess, which left the symbol handler with
 * zero modules and every address printing as "?+0x0". PSAPI enumeration works on a debugged child
 * (we hold full access) and is the reliable route. */
static void sym_load_modules(void) {
    if (!SymInitialize(g_proc, "build;.", FALSE))
        fprintf(stderr, "H3DBG: SymInitialize failed (%lu) - continuing with manual module load\n",
                GetLastError());

    HMODULE mods[2048];
    DWORD need = 0;
    if (!EnumProcessModulesEx(g_proc, mods, sizeof(mods), &need, LIST_MODULES_ALL)) {
        fprintf(stderr, "H3DBG: EnumProcessModulesEx failed (%lu)\n", GetLastError());
        return;
    }
    int n = (int)(need / sizeof(HMODULE));
    int loaded = 0;
    for (int i = 0; i < n; i++) {
        char path[MAX_PATH]; path[0] = 0;
        if (!GetModuleFileNameExA(g_proc, mods[i], path, MAX_PATH)) continue;
        MODULEINFO mi;
        if (!GetModuleInformation(g_proc, mods[i], &mi, sizeof(mi))) continue;
        if (SymLoadModuleEx(g_proc, NULL, path, NULL,
                            (DWORD64)(uintptr_t)mi.lpBaseOfDll, mi.SizeOfImage, NULL, 0))
            loaded++;
    }
    fprintf(stderr, "H3DBG: symbols: %d/%d modules loaded (primary exe PDB: build/*.pdb)\n",
            loaded, n);
}

/* Print one stack frame: module!symbol+off [file:line] */
static void print_frame(HANDLE thread, STACKFRAME64 *sf) {
    char symbuf[sizeof(SYMBOL_INFO) + 512];
    SYMBOL_INFO *sym = (SYMBOL_INFO *)symbuf;
    sym->SizeOfStruct = sizeof(SYMBOL_INFO);
    sym->MaxNameLen = 511;

    DWORD64 disp = 0;
    IMAGEHLP_LINE64 line; ZeroMemory(&line, sizeof(line));
    line.SizeOfStruct = sizeof(line);
    DWORD line_disp = 0;

    DWORD64 addr = sf->AddrPC.Offset;
    const char *name = "?";
    char modname[MAX_PATH] = "?";
    IMAGEHLP_MODULE64 mi; ZeroMemory(&mi, sizeof(mi));
    mi.SizeOfStruct = sizeof(mi);
    if (SymGetModuleInfo64(g_proc, addr, &mi)) {
        const char *b = strrchr(mi.ImageName, '\\');
        snprintf(modname, sizeof(modname), "%s", b ? b + 1 : mi.ImageName);
    }

    if (SymFromAddr(g_proc, addr, &disp, sym)) {
        name = sym->Name;
        if (SymGetLineFromAddr64(g_proc, addr, &line_disp, &line))
            fprintf(stderr, "  %s!%s+0x%llx  [%s:%lu]\n", modname, name,
                    (unsigned long long)disp, line.FileName, (unsigned long)line.LineNumber);
        else
            fprintf(stderr, "  %s!%s+0x%llx\n", modname, name, (unsigned long long)disp);
    } else {
        fprintf(stderr, "  %s+0x%llx\n", modname, (unsigned long long)(addr - (mi.BaseOfImage ? mi.BaseOfImage : 0)));
    }
    (void)thread;
}

static void sym_one(DWORD64 addr, const char *tag) {
    char symbuf[sizeof(SYMBOL_INFO) + 512];
    SYMBOL_INFO *sym = (SYMBOL_INFO *)symbuf;
    sym->SizeOfStruct = sizeof(SYMBOL_INFO);
    sym->MaxNameLen = 511;
    DWORD64 disp = 0;
    IMAGEHLP_LINE64 line; ZeroMemory(&line, sizeof(line));
    line.SizeOfStruct = sizeof(line);
    DWORD line_disp = 0;

    IMAGEHLP_MODULE64 mi; ZeroMemory(&mi, sizeof(mi));
    mi.SizeOfStruct = sizeof(mi);
    char modname[MAX_PATH] = "?";
    if (SymGetModuleInfo64(g_proc, addr, &mi)) {
        const char *b = strrchr(mi.ImageName, '\\');
        snprintf(modname, sizeof(modname), "%s", b ? b + 1 : mi.ImageName);
    }
    if (SymFromAddr(g_proc, addr, &disp, sym)) {
        if (SymGetLineFromAddr64(g_proc, addr, &line_disp, &line))
            fprintf(stderr, "  %s0x%016llx  %s!%s+0x%llx  [%s:%lu]\n", tag,
                    (unsigned long long)addr, modname, sym->Name, (unsigned long long)disp,
                    line.FileName, (unsigned long)line.LineNumber);
        else
            fprintf(stderr, "  %s0x%016llx  %s!%s+0x%llx\n", tag, (unsigned long long)addr,
                    modname, sym->Name, (unsigned long long)disp);
    } else {
        fprintf(stderr, "  %s0x%016llx  %s+0x%llx\n", tag, (unsigned long long)addr, modname,
                (unsigned long long)(mi.BaseOfImage ? addr - mi.BaseOfImage : 0));
    }
}

static void dump_stack(HANDLE thread) {
    CONTEXT ctx;
    ZeroMemory(&ctx, sizeof(ctx));
    ctx.ContextFlags = CONTEXT_FULL;
    if (!GetThreadContext(thread, &ctx)) {
        fprintf(stderr, "H3DBG: GetThreadContext failed (%lu)\n", GetLastError());
        return;
    }

    fprintf(stderr, "H3DBG: fault PC:\n");
    sym_one(ctx.Rip, "  * ");

    /* StackWalk64 needs a valid exception context and silently yields nothing for a second-chance
     * fastfail. A raw scan is blunt but honest: walk the stack for qwords that land inside a
     * loaded module and symbolize those. On x64 that recovers the return-address chain. */
    const unsigned char *sp = (const unsigned char *)(uintptr_t)ctx.Rsp;
    SIZE_T got = 0;
    unsigned char buf[0x1200];
    if (!ReadProcessMemory(g_proc, sp, buf, sizeof(buf), &got) || got < sizeof(DWORD64)) {
        fprintf(stderr, "H3DBG: ReadProcessMemory(rsp) failed (%lu)\n", GetLastError());
        return;
    }
    fprintf(stderr, "H3DBG: stack scan from rsp=0x%llx (%llu bytes):\n",
            (unsigned long long)ctx.Rsp, (unsigned long long)got);
    int shown = 0;
    for (SIZE_T off = 0; off + sizeof(DWORD64) <= got && shown < 28; off += sizeof(DWORD64)) {
        DWORD64 v;
        memcpy(&v, buf + off, sizeof(v));
        if (v < 0x10000) continue;
        IMAGEHLP_MODULE64 mi; ZeroMemory(&mi, sizeof(mi));
        mi.SizeOfStruct = sizeof(mi);
        if (!SymGetModuleInfo64(g_proc, v, &mi)) continue;   /* not code */
        char tag[32];
        snprintf(tag, sizeof(tag), "  +%03llx ", (unsigned long long)off);
        sym_one(v, tag);
        shown++;
    }
    if (!shown) fprintf(stderr, "  (no return addresses found in the first 0x%llx bytes)\n",
                        (unsigned long long)got);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: h3_dbg.exe <exe> [args...]\n");
        return 2;
    }

    char cmd[8192];
    build_cmdline(cmd, sizeof(cmd), argc, argv);

    STARTUPINFOA si; ZeroMemory(&si, sizeof(si)); si.cb = sizeof(si);
    PROCESS_INFORMATION pi; ZeroMemory(&pi, sizeof(pi));
    /* Child inherits our console handles so its own output interleaves with ours. */
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);

    fprintf(stderr, "H3DBG: launching: %s\n", cmd);
    if (!CreateProcessA(NULL, cmd, NULL, NULL, TRUE,
                        DEBUG_ONLY_THIS_PROCESS | CREATE_NEW_PROCESS_GROUP,
                        NULL, NULL, &si, &pi)) {
        fprintf(stderr, "H3DBG: CreateProcess failed (%lu)\n", GetLastError());
        return 2;
    }
    g_proc = pi.hProcess;
    sym_init_defaults();
    /* Modules are loaded manually (see sym_load_modules): invading the process fails on this box
     * and a debugger without symbols answers the wrong question with confidence. */
    sym_load_modules();

    DEBUG_EVENT ev;
    DWORD continue_status = DBG_CONTINUE;
    for (;;) {
        if (!WaitForDebugEvent(&ev, INFINITE)) break;
        continue_status = DBG_CONTINUE;

        switch (ev.dwDebugEventCode) {
        case CREATE_PROCESS_DEBUG_EVENT:
            if (ev.u.CreateProcessInfo.hFile) CloseHandle(ev.u.CreateProcessInfo.hFile);
            break;

        case LOAD_DLL_DEBUG_EVENT:
            if (ev.u.LoadDll.hFile) CloseHandle(ev.u.LoadDll.hFile);
            break;

        case EXCEPTION_DEBUG_EVENT: {
            EXCEPTION_RECORD *er = &ev.u.Exception.ExceptionRecord;
            DWORD code = er->ExceptionCode;
            int first = ev.u.Exception.dwFirstChance;

            /* 0x80000003 = breakpoint (loader breakpoint, __debugbreak); ignore quietly unless
             * it is ours to report. Everything else is worth a stack. */
            if (code == EXCEPTION_BREAKPOINT && first) {
                continue_status = DBG_CONTINUE;
                break;
            }
            if (code == 0x406D1388) {   /* SetThreadName - noise */
                continue_status = DBG_EXCEPTION_NOT_HANDLED;
                break;
            }

            fprintf(stderr, "H3DBG: exception 0x%08lX (%s) at 0x%p, thread %lu, %s chance\n",
                    (unsigned long)code,
                    code == 0xC0000409 ? "STACK_BUFFER_OVERRUN / fastfail" :
                    code == 0xC0000005 ? "ACCESS_VIOLATION" :
                    code == 0x80000003 ? "BREAKPOINT" : "other",
                    er->ExceptionAddress, ev.dwThreadId, first ? "first" : "second");

            if (er->NumberParameters > 0)
                fprintf(stderr, "H3DBG: params: %llu %llu\n",
                        (unsigned long long)er->ExceptionInformation[0],
                        (unsigned long long)er->ExceptionInformation[1]);

            g_faulted = 1;
            /* Load symbols here, not at CreateProcess: at create time the child's loader has not
             * run and EnumProcessModulesEx returns ERROR_PARTIAL_COPY (299), which left every
             * address unresolved. At exception time the address space is complete. */
            if (!g_mods_loaded) { sym_load_modules(); g_mods_loaded = 1; }
            HANDLE th = OpenThread(THREAD_ALL_ACCESS, FALSE, ev.dwThreadId);
            if (th) {
                dump_stack(th);
                CloseHandle(th);
            }
            /* Terminate rather than loop: we already have what we came for, and continuing a
             * fastfail just re-raises it forever. */
            TerminateProcess(pi.hProcess, code);
            continue_status = DBG_CONTINUE;
            break;
        }

        case EXIT_PROCESS_DEBUG_EVENT:
            fprintf(stderr, "H3DBG: child exit code 0x%08lX\n", (unsigned long)ev.u.ExitProcess.dwExitCode);
            goto done;

        default: break;
        }

        ContinueDebugEvent(ev.dwProcessId, ev.dwThreadId, continue_status);
    }

done:
    SymCleanup(g_proc);
    WaitForSingleObject(pi.hProcess, 2000);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return g_faulted ? 1 : 0;
}
