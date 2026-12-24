// platform.h'nin Windows uygulaması.
//
// Windows'un metin API'leri UTF-16'dır; runtime ise her yerde UTF-8 kullanır.
// Yollar, ortam değişkenleri ve argümanlar sınırda çevrilir (utf8_to_wide,
// wide_to_utf8). Konsol da başlangıçta UTF-8'e alınır; aksi halde print'in
// yazdığı Türkçe harfler bozuk görünürdü.
//
// Bağlanacak sistem kütüphaneleri: ws2_32 (soketler), shell32 (argümanlar).

#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include "platform.h"

#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <shellapi.h>

#include <io.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#ifdef _MSC_VER
#pragma comment(lib, "ws2_32")
#pragma comment(lib, "shell32")
#endif

_Static_assert(sizeof(mr_mutex) == sizeof(SRWLOCK), "mr_mutex SRWLOCK'u tutmali");
_Static_assert(sizeof(mr_cond) == sizeof(CONDITION_VARIABLE), "mr_cond CONDITION_VARIABLE'i tutmali");
_Static_assert(sizeof(mr_socket) >= sizeof(SOCKET), "mr_socket SOCKET'i tutmali");

// ---------------------------------------------------------------------------
// UTF-8 <-> UTF-16
// ---------------------------------------------------------------------------

// Sonuç çağıranındır (free). Geçersiz UTF-8'de NULL.
static wchar_t* utf8_to_wide(const char* text) {
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text, -1, NULL, 0);
    if (n <= 0) return NULL;
    wchar_t* wide = malloc((size_t)n * sizeof *wide);
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text, -1, wide, n);
    return wide;
}

static char* wide_to_utf8(const wchar_t* wide) {
    int n = WideCharToMultiByte(CP_UTF8, 0, wide, -1, NULL, 0, NULL, NULL);
    if (n <= 0) return NULL;
    char* text = malloc((size_t)n);
    WideCharToMultiByte(CP_UTF8, 0, wide, -1, text, n, NULL, NULL);
    return text;
}

// ---------------------------------------------------------------------------
// aligned_alloc
// ---------------------------------------------------------------------------

// MLIR'in görev ve paralel döngü indirmesi coroutine çerçevelerini C11'in
// aligned_alloc'u ile ayırır ve düz free ile bırakır (AsyncToLLVM). Windows'un
// C kütüphanesinde aligned_alloc yoktur; _aligned_malloc ise _aligned_free
// ister. malloc Windows x64 ve ARM64'te 16 bayta hizalı adres verir; çerçeve
// hizalaması da en fazla budur (askıya alma noktasında vektör değeri
// yaşamaz). Daha büyüğü istenirse free ile uyumlu verilemez: program durur.
void* aligned_alloc(size_t alignment, size_t size) {
    if (alignment > 16) {
        fprintf(stderr, "calisma zamani hatasi: aligned_alloc: %zu baytlik hizalama Windows'ta "
                        "desteklenmiyor (en fazla 16)\n", alignment);
        fflush(stderr);
        mr_exit_now(1);
    }
    return malloc(size);
}

// ---------------------------------------------------------------------------
// Program
// ---------------------------------------------------------------------------

// Argümanlar program başlamadan önce bir kez UTF-8'e çevrilir.
static int saved_argc;
static char** saved_argv;

__attribute__((constructor)) static void start_up(void) {
    int argc = 0;
    wchar_t** wide = CommandLineToArgvW(GetCommandLineW(), &argc);
    saved_argv = calloc((size_t)argc + 1, sizeof *saved_argv);
    for (int i = 0; i < argc; ++i) saved_argv[i] = wide_to_utf8(wide[i]);
    saved_argc = argc;
    LocalFree(wide);

    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
}

_Noreturn void mr_exit_now(int code) {
    TerminateProcess(GetCurrentProcess(), (UINT)code);
    _Exit(code); // (TerminateProcess kendi sürecinde dönmez)
}

void* mr_library_open(const char* name) {
    wchar_t* wide = utf8_to_wide(name);
    if (!wide) return NULL;
    // (Yalnızca sistem dizinlerinde ve programın yanında aranır; çalışma
    // dizinindeki aynı adlı bir DLL yüklenmez. Tam yolla verilen DLL'in
    // bağımlılıkları kendi dizininde de aranır.)
    DWORD flags = LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
    if (wcschr(wide, L'\\') || wcschr(wide, L'/')) flags |= LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR;
    HMODULE module = LoadLibraryExW(wide, NULL, flags);
    free(wide);
    return (void*)module;
}

void* mr_library_symbol(void* library, const char* name) {
    return (void*)GetProcAddress((HMODULE)library, name);
}

int mr_call_guarded(int (*fn)(void)) { return fn(); }

int mr_arg_count(void) { return saved_argc; }
const char* mr_arg(int index) { return saved_argv[index]; }

char* mr_getenv(const char* name) {
    wchar_t* wname = utf8_to_wide(name);
    if (!wname) return NULL;
    char* result = NULL;
    DWORD n = GetEnvironmentVariableW(wname, NULL, 0);
    if (n > 0) {
        wchar_t* value = malloc((size_t)n * sizeof *value);
        if (GetEnvironmentVariableW(wname, value, n) < n) result = wide_to_utf8(value);
        free(value);
    }
    free(wname);
    return result;
}

// ---------------------------------------------------------------------------
// Standart akışlar, dosyalar
// ---------------------------------------------------------------------------

void mr_lock_stream(FILE* stream) { _lock_file(stream); }
void mr_unlock_stream(FILE* stream) { _unlock_file(stream); }

FILE* mr_fopen(const char* path, const char* mode) {
    wchar_t* wpath = utf8_to_wide(path);
    wchar_t* wmode = utf8_to_wide(mode);
    FILE* file = wpath && wmode ? _wfopen(wpath, wmode) : NULL;
    free(wpath);
    free(wmode);
    return file;
}

int mr_remove(const char* path) {
    wchar_t* wpath = utf8_to_wide(path);
    const int ok = wpath && _wremove(wpath) == 0;
    free(wpath);
    return ok;
}

int mr_rename(const char* from, const char* to) {
    wchar_t* wfrom = utf8_to_wide(from);
    wchar_t* wto = utf8_to_wide(to);
    // (C'nin rename'i Windows'ta var olan hedefin yerini almaz.)
    const int ok = wfrom && wto && MoveFileExW(wfrom, wto, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
    free(wfrom);
    free(wto);
    return ok;
}

int mr_file_sync(FILE* file) { return fflush(file) == 0 && _commit(_fileno(file)) == 0; }

int mr_file_exists(const char* path) {
    wchar_t* wpath = utf8_to_wide(path);
    const int ok = wpath && GetFileAttributesW(wpath) != INVALID_FILE_ATTRIBUTES;
    free(wpath);
    return ok;
}

// ---------------------------------------------------------------------------
// Zaman
// ---------------------------------------------------------------------------

double mr_monotonic_seconds(void) {
    LARGE_INTEGER counter, frequency;
    QueryPerformanceCounter(&counter);
    QueryPerformanceFrequency(&frequency);
    return (double)counter.QuadPart / (double)frequency.QuadPart;
}

double mr_wall_seconds(void) {
    // FILETIME: 1601'den beri 100 ns'lik adımlar.
    FILETIME now;
    GetSystemTimePreciseAsFileTime(&now);
    const uint64_t ticks = ((uint64_t)now.dwHighDateTime << 32) | now.dwLowDateTime;
    const uint64_t unix_epoch = 116444736000000000ULL;  // 1970-01-01, aynı birimle
    return (double)(ticks - unix_epoch) / 1e7;
}

void mr_sleep_seconds(double seconds) {
    if (seconds <= 0) return;
    const double ms = seconds * 1000.0;
    Sleep(ms >= (double)INFINITE ? INFINITE - 1 : (DWORD)(ms + 0.999));
}

// ---------------------------------------------------------------------------
// İş parçacıkları
// ---------------------------------------------------------------------------

typedef struct {
    void (*fn)(void*);
    void* arg;
} ThreadStart;

static DWORD WINAPI thread_main(LPVOID argument) {
    ThreadStart start = *(ThreadStart*)argument;
    free(argument);
    start.fn(start.arg);
    return 0;
}

int mr_thread_start(void (*fn)(void*), void* arg) {
    ThreadStart* start = malloc(sizeof *start);
    if (!start) return 0;
    start->fn = fn;
    start->arg = arg;
    HANDLE thread = CreateThread(NULL, 8u << 20, thread_main, start, STACK_SIZE_PARAM_IS_A_RESERVATION, NULL);
    if (!thread) {
        free(start);
        return 0;
    }
    CloseHandle(thread); // (beklenmez)
    return 1;
}

int mr_cpu_count(void) {
    const DWORD n = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    return n > 0 ? (int)n : 1;
}

// ---------------------------------------------------------------------------
// Kilit ve koşul değişkeni (SRWLOCK ve CONDITION_VARIABLE bırakılmaz)
// ---------------------------------------------------------------------------

void mr_mutex_init(mr_mutex* m) { InitializeSRWLock((PSRWLOCK)m); }
void mr_mutex_destroy(mr_mutex* m) { (void)m; }
void mr_mutex_lock(mr_mutex* m) { AcquireSRWLockExclusive((PSRWLOCK)m); }
void mr_mutex_unlock(mr_mutex* m) { ReleaseSRWLockExclusive((PSRWLOCK)m); }

void mr_cond_init(mr_cond* c) { InitializeConditionVariable((PCONDITION_VARIABLE)c); }
void mr_cond_destroy(mr_cond* c) { (void)c; }
void mr_cond_wait(mr_cond* c, mr_mutex* m) {
    SleepConditionVariableSRW((PCONDITION_VARIABLE)c, (PSRWLOCK)m, INFINITE, 0);
}
void mr_cond_signal(mr_cond* c) { WakeConditionVariable((PCONDITION_VARIABLE)c); }
void mr_cond_broadcast(mr_cond* c) { WakeAllConditionVariable((PCONDITION_VARIABLE)c); }

// ---------------------------------------------------------------------------
// TCP soketleri (Winsock)
// ---------------------------------------------------------------------------

static INIT_ONCE winsock_once = INIT_ONCE_STATIC_INIT;

static BOOL CALLBACK start_winsock(PINIT_ONCE once, PVOID parameter, PVOID* context) {
    (void)once, (void)parameter, (void)context;
    WSADATA data;
    return WSAStartup(MAKEWORD(2, 2), &data) == 0;
}

static int ensure_winsock(void) { return InitOnceExecuteOnce(&winsock_once, start_winsock, NULL, NULL); }

static void wsa_error_text(DWORD code, char* buffer, size_t size) {
    char message[256];
    DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, NULL, code,
                             MAKELANGID(LANG_ENGLISH, SUBLANG_DEFAULT), message, sizeof message, NULL);
    while (n > 0 && (message[n - 1] == '\n' || message[n - 1] == '\r' || message[n - 1] == '.')) --n;
    message[n] = '\0';
    snprintf(buffer, size, "%s (WSA %lu)", n ? message : "bilinmeyen hata", (unsigned long)code);
}

void mr_socket_error_text(char* buffer, size_t size) { wsa_error_text((DWORD)WSAGetLastError(), buffer, size); }

// IPv4 adresi: "1.2.3.4" doğrudan, ad ise çözülerek. Başarısızsa 0 ve sebep `error`da.
static int resolve_ipv4(const char* host, struct in_addr* out, char* error, size_t error_size) {
    if (inet_pton(AF_INET, host, out) == 1) return 1;
    struct addrinfo hints, *list = NULL;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    const int rc = getaddrinfo(host, NULL, &hints, &list);
    if (rc != 0 || !list) {
        char reason[200];
        wsa_error_text((DWORD)(rc ? rc : WSAHOST_NOT_FOUND), reason, sizeof reason);
        snprintf(error, error_size, "adres cozulemedi: %s (%s)", host, reason);
        if (list) freeaddrinfo(list);
        return 0;
    }
    *out = ((struct sockaddr_in*)list->ai_addr)->sin_addr;
    freeaddrinfo(list);
    return 1;
}

mr_socket mr_tcp_listen(int port, int backlog, char* error, size_t error_size) {
    return mr_tcp_listen_on(NULL, port, backlog, error, error_size);
}

mr_socket mr_tcp_listen_on(const char* host, int port, int backlog, char* error, size_t error_size) {
    if (!ensure_winsock()) {
        snprintf(error, error_size, "Winsock baslatilamadi");
        return MR_NO_SOCKET;
    }
    struct sockaddr_in address;
    memset(&address, 0, sizeof address);
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_ANY);
    address.sin_port = htons((u_short)port);
    if (host && *host && !resolve_ipv4(host, &address.sin_addr, error, error_size)) return MR_NO_SOCKET;

    SOCKET s = WSASocketW(AF_INET, SOCK_STREAM, IPPROTO_TCP, NULL, 0, WSA_FLAG_NO_HANDLE_INHERIT);
    if (s == INVALID_SOCKET) goto fail;

    // Windows'ta SO_REUSEADDR başka bir sürecin aynı portu "çalmasına" izin
    // verir; doğrusu SO_EXCLUSIVEADDRUSE. Kapanan bağlantılar beklerken portu
    // yeniden dinlemek Windows'ta zaten engellenmez.
    BOOL yes = TRUE;
    setsockopt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char*)&yes, sizeof yes);

    if (bind(s, (struct sockaddr*)&address, sizeof address) == SOCKET_ERROR) goto fail;
    if (listen(s, backlog) == SOCKET_ERROR) goto fail;
    return (mr_socket)s;

fail:
    mr_socket_error_text(error, error_size);
    if (s != INVALID_SOCKET) closesocket(s);
    return MR_NO_SOCKET;
}

// Engellemeyen bir connect'in bitmesini bekler: 1 bağlandı, 0 zaman aşımı,
// -1 hata (*code: WSA kodu). (Başarısız bağlantıyı eski Windows sürümlerinde
// WSAPoll bildirmez; select'in "exceptfds"i bildirir.)
static int wait_connected(SOCKET s, double deadline, int* code) {
    for (;;) {
        fd_set writable, failed;
        FD_ZERO(&writable);
        FD_ZERO(&failed);
        FD_SET(s, &writable);
        FD_SET(s, &failed);
        struct timeval tv, *ptv = NULL;
        if (deadline > 0) {
            const double left = deadline - mr_monotonic_seconds();
            if (left <= 0) return 0;
            tv.tv_sec = (long)(left > 86400 ? 86400 : left);  // (döngü yeniden hesaplar)
            tv.tv_usec = left > 86400 ? 0 : (long)((left - (double)tv.tv_sec) * 1e6);  // (< 1e6 olmalı)
            ptv = &tv;
        }
        const int n = select(0, NULL, &writable, &failed, ptv);
        if (n == SOCKET_ERROR) {
            *code = WSAGetLastError();
            return -1;
        }
        if (n == 0) return 0;
        int soerr = 0;
        int length = sizeof soerr;
        getsockopt(s, SOL_SOCKET, SO_ERROR, (char*)&soerr, &length);
        if (FD_ISSET(s, &writable) && soerr == 0) return 1;
        *code = soerr ? soerr : WSAECONNREFUSED;
        return -1;
    }
}

mr_socket mr_tcp_connect(const char* host, int port, double timeout_seconds, char* error, size_t error_size) {
    if (!ensure_winsock()) {
        snprintf(error, error_size, "Winsock baslatilamadi");
        return MR_NO_SOCKET;
    }
    char service[16];
    snprintf(service, sizeof service, "%d", port);
    struct addrinfo hints, *list = NULL;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;
    const int rc = getaddrinfo(host, service, &hints, &list);
    if (rc != 0 || !list) {
        char reason[200];
        wsa_error_text((DWORD)(rc ? rc : WSAHOST_NOT_FOUND), reason, sizeof reason);
        snprintf(error, error_size, "adres cozulemedi: %s (%s)", host, reason);
        if (list) freeaddrinfo(list);
        return MR_NO_SOCKET;
    }
    const double deadline = timeout_seconds > 0 ? mr_monotonic_seconds() + timeout_seconds : 0;
    int code = 0, timed_out = 0;
    mr_socket result = MR_NO_SOCKET;
    for (struct addrinfo* a = list; a && result == MR_NO_SOCKET; a = a->ai_next) {
        SOCKET s = WSASocketW(a->ai_family, SOCK_STREAM, IPPROTO_TCP, NULL, 0, WSA_FLAG_NO_HANDLE_INHERIT);
        if (s == INVALID_SOCKET) {
            code = WSAGetLastError();
            continue;
        }
        mr_socket_set_nonblocking((mr_socket)s);
        int connected = 0;
        if (connect(s, a->ai_addr, (int)a->ai_addrlen) == 0) {
            connected = 1;
        } else if (WSAGetLastError() == WSAEWOULDBLOCK) {
            const int w = wait_connected(s, deadline, &code);
            connected = w == 1;
            timed_out = w == 0;
        } else {
            code = WSAGetLastError();
        }
        if (connected) {
            mr_socket_set_nodelay((mr_socket)s);
            result = (mr_socket)s;
        } else {
            closesocket(s);
            if (timed_out) break;
        }
    }
    freeaddrinfo(list);
    if (result == MR_NO_SOCKET) {
        if (timed_out) {
            snprintf(error, error_size, "%s:%d baglantisi zaman asimina ugradi (%g sn)", host, port, timeout_seconds);
        } else {
            char reason[200];
            wsa_error_text((DWORD)code, reason, sizeof reason);
            snprintf(error, error_size, "%s:%d baglanilamadi: %s", host, port, reason);
        }
    }
    return result;
}

void mr_socket_set_nodelay(mr_socket s) {
    BOOL yes = TRUE;
    setsockopt((SOCKET)s, IPPROTO_TCP, TCP_NODELAY, (const char*)&yes, sizeof yes);
}

int mr_socket_local_port(mr_socket s) {
    struct sockaddr_storage address;
    int length = sizeof address;
    if (getsockname((SOCKET)s, (struct sockaddr*)&address, &length) == SOCKET_ERROR) return -1;
    if (address.ss_family == AF_INET) return ntohs(((struct sockaddr_in*)&address)->sin_port);
    if (address.ss_family == AF_INET6) return ntohs(((struct sockaddr_in6*)&address)->sin6_port);
    return -1;
}

void mr_socket_peer_text(mr_socket s, char* buffer, size_t size) {
    struct sockaddr_storage address;
    int length = sizeof address;
    char ip[INET6_ADDRSTRLEN] = "";
    buffer[0] = '\0';
    if (getpeername((SOCKET)s, (struct sockaddr*)&address, &length) == SOCKET_ERROR) return;
    if (address.ss_family == AF_INET) {
        struct sockaddr_in* a = (struct sockaddr_in*)&address;
        if (inet_ntop(AF_INET, &a->sin_addr, ip, sizeof ip))
            snprintf(buffer, size, "%s:%d", ip, ntohs(a->sin_port));
    } else if (address.ss_family == AF_INET6) {
        struct sockaddr_in6* a = (struct sockaddr_in6*)&address;
        if (inet_ntop(AF_INET6, &a->sin6_addr, ip, sizeof ip))
            snprintf(buffer, size, "[%s]:%d", ip, ntohs(a->sin6_port));
    }
}

mr_socket mr_tcp_accept(mr_socket server, int* transient) {
    SOCKET s = accept((SOCKET)server, NULL, NULL);
    if (s == INVALID_SOCKET) {
        const int code = WSAGetLastError();
        if (code == WSAEWOULDBLOCK || code == WSAECONNRESET || code == WSAEINTR)
            *transient = MR_ACCEPT_NONE;
        else if (code == WSAEMFILE || code == WSAENOBUFS)
            *transient = MR_ACCEPT_EXHAUSTED;
        else
            *transient = MR_ACCEPT_FATAL;
        return MR_NO_SOCKET;
    }
    SetHandleInformation((HANDLE)s, HANDLE_FLAG_INHERIT, 0);
    *transient = MR_ACCEPT_FATAL;
    return (mr_socket)s;
}

void mr_socket_set_nonblocking(mr_socket s) {
    u_long yes = 1;
    ioctlsocket((SOCKET)s, FIONBIO, &yes);
}

// Windows'ta socketpair yok: 127.0.0.1 üzerinde geçici bir dinleyiciyle
// birbirine bağlanan iki TCP soketi.
int mr_socket_pair(mr_socket pair[2]) {
    if (!ensure_winsock()) return 0;
    SOCKET listener = WSASocketW(AF_INET, SOCK_STREAM, IPPROTO_TCP, NULL, 0, WSA_FLAG_NO_HANDLE_INHERIT);
    SOCKET a = INVALID_SOCKET, b = INVALID_SOCKET;
    if (listener == INVALID_SOCKET) return 0;
    struct sockaddr_in address;
    int size = sizeof address;
    memset(&address, 0, sizeof address);
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = 0;
    if (bind(listener, (struct sockaddr*)&address, sizeof address) == SOCKET_ERROR ||
        getsockname(listener, (struct sockaddr*)&address, &size) == SOCKET_ERROR ||
        listen(listener, 1) == SOCKET_ERROR)
        goto fail;
    a = WSASocketW(AF_INET, SOCK_STREAM, IPPROTO_TCP, NULL, 0, WSA_FLAG_NO_HANDLE_INHERIT);
    if (a == INVALID_SOCKET || connect(a, (struct sockaddr*)&address, sizeof address) == SOCKET_ERROR) goto fail;
    b = accept(listener, NULL, NULL);
    if (b == INVALID_SOCKET) goto fail;
    SetHandleInformation((HANDLE)b, HANDLE_FLAG_INHERIT, 0);
    closesocket(listener);
    pair[0] = (mr_socket)a;
    pair[1] = (mr_socket)b;
    return 1;
fail:
    if (a != INVALID_SOCKET) closesocket(a);
    closesocket(listener);
    return 0;
}

int mr_poll(mr_pollfd* fds, size_t count, int timeout_ms) {
    WSAPOLLFD small[64];
    WSAPOLLFD* p = count <= 64 ? small : malloc(count * sizeof *p);
    if (!p) return -1;
    for (size_t i = 0; i < count; ++i) {
        p[i].fd = (SOCKET)fds[i].fd;
        p[i].events = (SHORT)(((fds[i].events & MR_POLL_IN) ? POLLRDNORM : 0) |
                              ((fds[i].events & MR_POLL_OUT) ? POLLWRNORM : 0));
        p[i].revents = 0;
    }
    int n = WSAPoll(p, (ULONG)count, timeout_ms);
    for (size_t i = 0; i < count; ++i) {
        const SHORT r = p[i].revents;
        fds[i].revents = (short)(((r & (POLLRDNORM | POLLRDBAND)) ? MR_POLL_IN : 0) |
                                 ((r & POLLWRNORM) ? MR_POLL_OUT : 0) |
                                 ((r & (POLLERR | POLLHUP | POLLNVAL)) ? MR_POLL_ERR : 0));
    }
    if (p != small) free(p);
    return n == SOCKET_ERROR ? -1 : n;
}

void mr_socket_set_timeout(mr_socket s, int seconds) {
    DWORD ms = (DWORD)seconds * 1000;  // Windows'ta zaman aşımı milisaniyedir
    setsockopt((SOCKET)s, SOL_SOCKET, SO_RCVTIMEO, (const char*)&ms, sizeof ms);
    setsockopt((SOCKET)s, SOL_SOCKET, SO_SNDTIMEO, (const char*)&ms, sizeof ms);
}

int mr_socket_send_all(mr_socket s, const char* data, size_t length, int timeout_seconds) {
    const double deadline = mr_monotonic_seconds() + timeout_seconds;
    while (length > 0) {
        const int chunk = length > INT_MAX ? INT_MAX : (int)length;
        const int n = send((SOCKET)s, data, chunk, 0);
        if (n == SOCKET_ERROR) {
            const int code = WSAGetLastError();
            if (code == WSAEINTR) continue;
            if (code != WSAEWOULDBLOCK) return 0;
            // Gönderim tamponu dolu: yazılabilir olana kadar bekle.
            const double left = deadline - mr_monotonic_seconds();
            if (left <= 0) return 0;
            mr_pollfd p = {s, MR_POLL_OUT, 0};
            if (mr_poll(&p, 1, (int)(left * 1000) + 1) < 0) return 0;
            continue;
        }
        data += n;
        length -= (size_t)n;
    }
    return 1;
}

int64_t mr_socket_send_some(mr_socket s, const char* data, size_t length) {
    const int chunk = length > INT_MAX ? INT_MAX : (int)length;
    for (;;) {
        const int n = send((SOCKET)s, data, chunk, 0);
        if (n != SOCKET_ERROR) return n;
        const int code = WSAGetLastError();
        if (code == WSAEINTR) continue;
        if (code == WSAEWOULDBLOCK) return 0;
        return MR_SEND_ERROR;
    }
}

int64_t mr_socket_recv(mr_socket s, char* buffer, size_t capacity) {
    const int chunk = capacity > INT_MAX ? INT_MAX : (int)capacity;
    for (;;) {
        const int n = recv((SOCKET)s, buffer, chunk, 0);
        if (n >= 0) return n;
        const int code = WSAGetLastError();
        if (code == WSAEINTR) continue;
        if (code == WSAEWOULDBLOCK) return MR_RECV_WOULD_BLOCK;
        return code == WSAETIMEDOUT ? MR_RECV_TIMEOUT : MR_RECV_ERROR;
    }
}

void mr_socket_close(mr_socket s) {
    shutdown((SOCKET)s, SD_SEND);
    closesocket((SOCKET)s);
}

void mr_socket_shutdown_write(mr_socket s) { shutdown((SOCKET)s, SD_SEND); }

#endif // _WIN32
