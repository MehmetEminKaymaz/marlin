// std.tcp — TCP istemcisi ve çok bağlantılı TCP sunucusu (bkz. std/tcp.marl).
//
// Bağlantı, sunucu ve mesaj marlin tarafına adres olarak (int64) verilir.
//
// İSTEMCİ (Conn)
//
//   connect(host, port, zaman_aşımı)   bağlanır (ad çözülür; IPv4 / IPv6)
//   send(bağlantı, veri)               bütün baytları gönderir
//   read / read_line / read_exact      okur (tamponlu; aşağıya bakın)
//   close(bağlantı)                    kapatır, belleği bırakır
//
// Soket engellemeyen kiptedir; beklemeler poll ile yapılır, böylece her işlem
// bağlantının zaman aşımına uyar (0: sınırsız). Gelen baytlar bağlantının
// tamponunda toplanır: read_line satır sonuna, read_exact n bayta kadar
// okur, fazlası sonraki okumaya kalır.
//
// Her işlem bağlantının durumunu günceller:
//   ok      son işlem başarılı mı?
//   closed  bağlantı kullanılamaz: karşı taraf kapattı ya da hata oldu
//   error   son hatanın açıklaması ("" yoksa)
// Zaman aşımı bağlantıyı kapatmaz (ok yanlış, closed doğru değil): okuma
// yeniden denenebilir, tampondaki baytlar kaybolmaz.
//
// SUNUCU (Server, Message)
//
// HTTP sunucusundaki olay döngüsünün aynısı (bkz. std_http.c): açık
// bağlantılar sunucudadır; next dinleyen soketi ve bütün bağlantıları poll
// ile birlikte bekler, gelen baytları bağlantının tamponuna ekler ve
// tamamlanmış bir MESAJ döndürür. Böylece yavaş ya da boştaki bir istemci
// diğerlerini bekletmez. Mesajın sınırı sunucunun kipine bağlıdır:
//
//   satır kipi (varsayılan)  mesaj bir satırdır; sonundaki \n (ve \r) atılır.
//                            En fazla max_line bayt (aşan bağlantı kapanır).
//   ham kip (raw)            mesaj, o an gelmiş baytların tamamıdır (en fazla
//                            64 KB); çerçevelemeyi program yapar.
//
// Mesajı veren bağlantı, mesaj yanıtlanana kadar (reply / done / drop)
// sunucudan alınır: aynı bağlantının sonraki mesajı bu sırada verilmez, yani
// bir bağlantının mesajları sırayla işlenir; farklı bağlantılarınki aynı anda
// (serve_concurrent: görevler) işlenebilir. reply ve done bağlantıyı sunucuya
// geri verir; next o sırada poll'da bekliyorsa onu bir soket çiftiyle (wake)
// uyandırır. Tek iş parçacıklı döngüde (next ve reply aynı iş parçacığında)
// next beklemediği için uyandırmaya gerek kalmaz: mesaj başına sistem çağrısı
// yapılmaz.
//
// Kapanan her bağlantı için next bir kez "closed" mesajı döndürür (veri
// boş): program bağlantıya ait durumu bırakabilir. Kapanma sebebi önemsizdir
// (istemci kapattı, hata, zaman aşımı, drop).
//
// Gönderme: reply ve push beklemez. Gönderilen baytlar önce doğrudan sokete
// yazılır; soketin gönderim tamponu doluysa (istemci okumuyor) kalanı
// bağlantının çıkış tamponunda bekler ve next onları poll ile (yazılabilir
// olunca) gönderir. Bir bağlantının yanıtları ve push'ları çağrı sırasıyla
// gider. Bağlantının tamponunda sırada bekleyen tamamlanmış bir mesaj daha
// varsa (istemci yanıt beklemeden art arda göndermiş: pipelining) yanıt
// gönderilmeden çıkış tamponuna eklenir; birikenler, sırası gelen son mesajın
// yanıtıyla tek gönderimde gider (Redis'teki gibi). Böylece art arda gelen
// mesajlarda her yanıt için ayrı bir sistem çağrısı yapılmaz; tek tek gelen
// mesajın yanıtı ise hemen gönderilir. Çıkışında OUTPUT_HIGH_WATER'dan fazlası bekleyen bağlantının yeni
// mesajı verilmez ve okunmaz (geri basınç). Çıkış tamponu max_output'u aşan
// ya da çıkışı 30 saniye hiç ilerlemeyen bağlantı kapanır.
//
// push(sunucu, numara, veri): mesaj beklemeden bir bağlantıya gönderir
// (bildirimler, abonelikler). Bağlantı herhangi bir iş parçacığından,
// herhangi bir durumdayken (next'te beklerken, mesajı işlenirken) push
// alabilir. Bağlantılar numaralarıyla bir tabloda durur; tablo, bütün
// bağlantıların çıkış tamponları ve sokete yazmak conn_lock ile korunur
// (bu kilit tutulurken yalnızca beklemeyen işler yapılır). Bağlantıyı yalnızca
// sahibi kapatır (next ya da mesajını işleyen): push'ta gönderim başarısız
// olursa bağlantı "bozuk" işaretlenir, sahibi onu kapatır.
//
// Zaman aşımı: boştaki bağlantı idle_timeout saniye sonra kapanır (0:
// sınırsız; varsayılan).
//
// Soket çağrıları platform katmanındadır (platform.h): aynı kod Linux, macOS
// ve Windows'ta derlenir.

#include "marlin_rt.h"
#include "platform.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void marlin_str_retain(int64_t s);
void marlin_str_release(int64_t s);

enum {
    DEFAULT_MAX_LINE = 1024 * 1024,     // satır kipinde en uzun satır
    RAW_CHUNK = 64 * 1024,              // ham kipte bir mesajın en fazla boyutu
    READ_CHUNK = 64 * 1024,             // istemcide read'in en fazla döndürdüğü
    SEND_TIMEOUT_SECONDS = 30,          // sunucu: yanıtı almayan istemci en fazla bu kadar beklenir
    MAX_CONNECTIONS = 10000,            // bunu aşınca yeni bağlantı kabul edilmez (bekler)
    OUTPUT_HIGH_WATER = 256 * 1024,     // çıkışında bundan fazlası bekleyen bağlantının yeni mesajı verilmez
    DEFAULT_MAX_OUTPUT = 32 * 1024 * 1024,  // bir bağlantının çıkış tamponu en fazla (aşan kapanır)
};

// Bir son ana kadar beklemek için poll süresi (ms): -1 sınırsız. Uzun süreler
// bir günle sınırlanır (çağıran döngüde yeniden hesaplar; int taşmasın).
static int poll_ms(double deadline, double now) {
    if (deadline <= 0) return -1;
    const double left = deadline - now;
    if (left <= 0) return 0;
    if (left > 86400) return 86400 * 1000;
    return (int)(left * 1000) + 1;
}

static void* checked_realloc(void* p, size_t size) {
    void* q = realloc(p, size);
    if (!q) marlin_rt_panic("tcp: bellek yetersiz");
    return q;
}

static void* checked_calloc(size_t size) {
    void* p = calloc(1, size);
    if (!p) marlin_rt_panic("tcp: bellek yetersiz");
    return p;
}

// ---------------------------------------------------------------------------
// Bayt tamponu: data[start .. start + length)
// ---------------------------------------------------------------------------

typedef struct {
    char* data;
    size_t start, length, capacity;
} Buffer;

// En az `extra` baytlık boş yer açar (gerekirse baştaki tüketilmiş kısmı atar).
static void buffer_reserve(Buffer* b, size_t extra) {
    if (b->start + b->length + extra <= b->capacity) return;
    if (b->start > 0) {
        memmove(b->data, b->data + b->start, b->length);
        b->start = 0;
        if (b->length + extra <= b->capacity) return;
    }
    size_t capacity = b->capacity ? b->capacity : 4096;
    while (capacity < b->length + extra) capacity *= 2;
    b->data = checked_realloc(b->data, capacity);
    b->capacity = capacity;
}

static void buffer_consume(Buffer* b, size_t n) {
    b->start += n;
    b->length -= n;
    if (b->length == 0) b->start = 0;
}

static char* buffer_begin(Buffer* b) { return b->data + b->start; }

// Sokette o an bekleyen baytları tampona ekler (engellemeyen soket).
// Sonuç: >0 eklenen bayt, 0 karşı taraf kapattı, MR_RECV_WOULD_BLOCK, MR_RECV_ERROR.
static int64_t buffer_receive(Buffer* b, mr_socket fd, size_t limit) {
    int64_t total = 0;
    for (;;) {
        if (limit && b->length >= limit) return total > 0 ? total : MR_RECV_WOULD_BLOCK;
        buffer_reserve(b, 16 * 1024);
        const size_t room = b->capacity - b->start - b->length;
        const int64_t n = mr_socket_recv(fd, b->data + b->start + b->length, room);
        if (n > 0) {
            b->length += (size_t)n;
            total += n;
            if ((size_t)n < room) return total;  // soket boşaldı (büyük olasılıkla)
            continue;
        }
        if (total > 0) return total;  // kapanma / hata sonraki çağrıda görülür
        return n;
    }
}

// Satır sonu: tamponun ilk \n'si; yoksa -1. (`*scanned`: önceki aramada
// bakılan bayt sayısı; aynı baytlara yeniden bakılmaz.)
static int64_t find_newline(Buffer* b, size_t* scanned) {
    const char* p = memchr(buffer_begin(b) + *scanned, '\n', b->length - *scanned);
    if (p) return p - buffer_begin(b);
    *scanned = b->length;
    return -1;
}

// Satırın metni (sonundaki \r atılır) ve tampondan çıkarılması.
static int64_t take_line(Buffer* b, size_t end, size_t consumed) {
    size_t length = end;
    if (length > 0 && buffer_begin(b)[length - 1] == '\r') --length;
    const int64_t line = marlin_rt_str_new(buffer_begin(b), (int64_t)length);
    buffer_consume(b, consumed);
    return line;
}

// ---------------------------------------------------------------------------
// İstemci bağlantısı
// ---------------------------------------------------------------------------

typedef struct {
    mr_socket fd;
    Buffer in;
    size_t scanned;     // read_line: tamponun bu kadarında \n yok
    double timeout;     // saniye; <= 0 sınırsız
    int ok, closed;
    char error[256];
} Conn;

static _Thread_local char connect_error[256];

static Conn* conn_of(int64_t handle, const char* operation) {
    if (!handle)
        marlin_rt_panic("tcp.%s: baglanti acik degil (connect basarisiz olmus; once 'ok' alanina bakin)", operation);
    return (Conn*)(intptr_t)handle;
}

static void conn_succeeded(Conn* c) {
    c->ok = 1;
    c->error[0] = '\0';
}

// Kalıcı hata: bağlantı kullanılamaz.
static void conn_failed(Conn* c, const char* reason) {
    c->ok = 0;
    c->closed = 1;
    snprintf(c->error, sizeof c->error, "%s", reason);
}

static void conn_failed_socket(Conn* c, const char* what) {
    char reason[200];
    mr_socket_error_text(reason, sizeof reason);
    char text[256];
    snprintf(text, sizeof text, "%s: %s", what, reason);
    conn_failed(c, text);
}

static void conn_timed_out(Conn* c) {
    c->ok = 0;
    snprintf(c->error, sizeof c->error, "zaman asimi (%g sn)", c->timeout);
}

static double deadline_of(const Conn* c) { return c->timeout > 0 ? mr_monotonic_seconds() + c->timeout : 0; }

// Okunacak bayt gelene kadar bekler ve tampona ekler. 1: bayt geldi; 0:
// başarısız (durum c'de: kapandı, hata ya da zaman aşımı).
static int conn_fill(Conn* c, double deadline) {
    if (c->closed) {
        if (c->error[0] == '\0') snprintf(c->error, sizeof c->error, "baglanti kapandi");
        c->ok = 0;
        return 0;
    }
    for (;;) {
        const int64_t n = buffer_receive(&c->in, c->fd, 0);
        if (n > 0) return 1;
        if (n == 0) {
            conn_failed(c, "baglanti kapandi");
            return 0;
        }
        if (n == MR_RECV_ERROR) {
            conn_failed_socket(c, "okunamadi");
            return 0;
        }
        // Henüz bayt yok: bekle.
        const int ms = poll_ms(deadline, mr_monotonic_seconds());
        if (ms == 0) {
            conn_timed_out(c);
            return 0;
        }
        mr_pollfd p = {c->fd, MR_POLL_IN, 0};
        const int r = mr_poll(&p, 1, ms);
        if (r < 0) {
            conn_failed_socket(c, "poll basarisiz");
            return 0;
        }
        if (r == 0 && deadline > 0 && mr_monotonic_seconds() >= deadline) {
            conn_timed_out(c);
            return 0;
        }
    }
}

int64_t marlin_tcp_connect(int64_t host, int32_t port, double timeout) {
    connect_error[0] = '\0';
    if (port < 1 || port > 65535) {
        snprintf(connect_error, sizeof connect_error, "gecersiz port: %d (1..65535 olmali)", port);
        return 0;
    }
    char reason[256];
    const mr_socket fd = mr_tcp_connect(marlin_rt_str_data(host), port, timeout, reason, sizeof reason);
    if (fd == MR_NO_SOCKET) {
        snprintf(connect_error, sizeof connect_error, "%s", reason);
        return 0;
    }
    Conn* c = checked_calloc(sizeof *c);
    c->fd = fd;
    c->ok = 1;
    return (int64_t)(intptr_t)c;
}

// Bu iş parçacığında son connect hatasının açıklaması.
int64_t marlin_tcp_connect_error(void) { return marlin_rt_str_from_text(connect_error); }

void marlin_tcp_set_timeout(int64_t handle, double seconds) {
    Conn* c = conn_of(handle, "set_timeout");
    if (seconds < 0) marlin_rt_panic("tcp.set_timeout: sure negatif olamaz (%g)", seconds);
    c->timeout = seconds;
}

int32_t marlin_tcp_send(int64_t handle, int64_t data) {
    Conn* c = conn_of(handle, "send");
    if (c->closed) {
        c->ok = 0;
        if (c->error[0] == '\0') snprintf(c->error, sizeof c->error, "baglanti kapandi");
        return 0;
    }
    // (send_all tamsayı saniye ister; sınırsız için çok uzun bir süre: 1e6 sn.
    // Daha büyüğü send_all'daki milisaniye hesabını taşırır.)
    const int seconds = c->timeout > 0 ? (c->timeout < 1e6 ? (int)c->timeout + 1 : 1000000) : 1000000;
    if (!mr_socket_send_all(c->fd, marlin_rt_str_data(data), (size_t)marlin_str_len(data), seconds)) {
        conn_failed_socket(c, "gonderilemedi");
        return 0;
    }
    conn_succeeded(c);
    return 1;
}

// Gelmiş baytlardan en fazla `max`ı; tampon boşsa en az bir bayt gelene kadar bekler.
int64_t marlin_tcp_read(int64_t handle, int64_t max) {
    Conn* c = conn_of(handle, "read");
    if (max <= 0) marlin_rt_panic("tcp.read: en fazla bayt sayisi pozitif olmali (%lld)", (long long)max);
    if (c->in.length == 0 && !conn_fill(c, deadline_of(c))) return marlin_rt_str_new("", 0);
    const size_t n = c->in.length < (size_t)max ? c->in.length : (size_t)max;
    const int64_t result = marlin_rt_str_new(buffer_begin(&c->in), (int64_t)n);
    buffer_consume(&c->in, n);
    c->scanned = 0;
    conn_succeeded(c);
    return result;
}

// Bir satır (sonundaki \n ve \r olmadan). Karşı taraf kapattığında tamponda
// satır sonu olmayan baytlar kalmışsa son satır olarak onlar döner; sonraki
// okuma "baglanti kapandi" ile başarısız olur.
int64_t marlin_tcp_read_line(int64_t handle, int64_t max) {
    Conn* c = conn_of(handle, "read_line");
    if (max <= 0) marlin_rt_panic("tcp.read_line: en uzun satir pozitif olmali (%lld)", (long long)max);
    const double deadline = deadline_of(c);
    for (;;) {
        const int64_t end = find_newline(&c->in, &c->scanned);
        if (end >= 0) {
            c->scanned = 0;
            conn_succeeded(c);
            return take_line(&c->in, (size_t)end, (size_t)end + 1);
        }
        if (c->in.length > (size_t)max) {
            char text[128];
            snprintf(text, sizeof text, "satir cok uzun (en fazla %lld bayt)", (long long)max);
            conn_failed(c, text);
            return marlin_rt_str_new("", 0);
        }
        if (!conn_fill(c, deadline)) {
            if (c->closed && c->in.length > 0 && strcmp(c->error, "baglanti kapandi") == 0) {
                // Son satır: satır sonu olmadan bitmiş.
                c->scanned = 0;
                const size_t n = c->in.length;
                const int64_t line = take_line(&c->in, n, n);
                conn_succeeded(c);  // (closed kalır: sonraki okuma başarısız olur)
                return line;
            }
            return marlin_rt_str_new("", 0);
        }
    }
}

// Tam olarak n bayt. Bağlantı n bayt gelmeden kapanırsa gelenler atılır.
int64_t marlin_tcp_read_exact(int64_t handle, int64_t n) {
    Conn* c = conn_of(handle, "read_exact");
    if (n < 0) marlin_rt_panic("tcp.read_exact: bayt sayisi negatif olamaz (%lld)", (long long)n);
    const double deadline = deadline_of(c);
    while (c->in.length < (size_t)n) {
        if (!conn_fill(c, deadline)) {
            if (c->closed && strcmp(c->error, "baglanti kapandi") == 0) {
                snprintf(c->error, sizeof c->error, "baglanti kapandi (%lld bayt beklenirken %zu bayt geldi)",
                         (long long)n, c->in.length);
                buffer_consume(&c->in, c->in.length);
            }
            return marlin_rt_str_new("", 0);
        }
    }
    const int64_t result = marlin_rt_str_new(buffer_begin(&c->in), n);
    buffer_consume(&c->in, (size_t)n);
    c->scanned = 0;
    conn_succeeded(c);
    return result;
}

int32_t marlin_tcp_ok(int64_t handle) { return conn_of(handle, "ok")->ok; }
int32_t marlin_tcp_closed(int64_t handle) { return conn_of(handle, "closed")->closed; }
int64_t marlin_tcp_error(int64_t handle) { return marlin_rt_str_from_text(conn_of(handle, "error")->error); }

int64_t marlin_tcp_peer(int64_t handle) {
    char text[80];
    mr_socket_peer_text(conn_of(handle, "peer")->fd, text, sizeof text);
    return marlin_rt_str_from_text(text);
}

// Yazma yönünü kapatır: karşı taraf verinin bittiğini görür; okumaya devam edilebilir.
void marlin_tcp_close_write(int64_t handle) {
    Conn* c = conn_of(handle, "close_write");
    mr_socket_shutdown_write(c->fd);
}

void marlin_tcp_close(int64_t handle) {
    if (!handle) return;
    Conn* c = (Conn*)(intptr_t)handle;
    mr_socket_close(c->fd);
    free(c->in.data);
    free(c);
}

// ---------------------------------------------------------------------------
// Sunucu
// ---------------------------------------------------------------------------

typedef struct {
    mr_socket fd;
    int64_t id;             // sunucuda tekil bağlantı numarası (1, 2, ...)
    Buffer in;
    size_t scanned;         // satır kipi: tamponun bu kadarında \n yok
    double last_activity;   // son bayt geldiği an (boşta kalma süresi için)
    int eof;                // istemci yazma yönünü kapattı: tampondakiler verilir, sonra kapanır
    char peer[80];
    // conn_lock ile:
    Buffer out;             // gönderilmeyi bekleyen baytlar
    double out_progress;    // çıkışın son ilerlediği an (out boş değilken)
    int broken;             // gönderim başarısız ya da çıkış sınırı aşıldı: sahibi kapatır
} ServerConn;

// Açık bağlantılar numaralarıyla (açık adresleme, doğrusal yoklama).
typedef struct {
    ServerConn** slots;
    size_t capacity, count;   // capacity 2'nin kuvveti (ya da 0)
} ConnTable;

typedef struct {
    ServerConn** items;
    size_t count, capacity;
} ConnList;

typedef struct {
    mr_socket listener;
    mr_socket wake[2];        // reply / done wake[1]'e yazar; next wake[0]'ı da bekler
    int raw;                  // ham kip (değilse satır kipi)
    size_t max_line;
    double idle_timeout;      // saniye; <= 0 sınırsız
    int64_t last_id;
    mr_mutex next_lock;       // next'i aynı anda tek iş parçacığı yürütür
    ConnList open;            // bekleyen bağlantılar (yalnızca next_lock tutulurken)
    mr_mutex returned_lock;
    ConnList returned;        // mesajı yanıtlanıp geri verilen bağlantılar
    int64_t* closed_ids;      // bildirilecek kapanmalar (returned_lock ile)
    size_t closed_count, closed_capacity;
    int polling;              // next poll'da bekliyor (returned_lock ile)
    int wake_sent;            // bu bekleyiş için wake'e yazıldı (returned_lock ile)
    mr_mutex conn_lock;       // table ve bütün bağlantıların out / broken alanları
    ConnTable table;          // açık bağlantılar (push için)
    size_t max_output;
} Server;

typedef struct {
    Server* server;
    ServerConn* conn;       // kapanma mesajında NULL
    int64_t id;
    int64_t data;           // mesajın metni (marlin stringi; mesaj bırakılırken bırakılır)
    int closed;             // bağlantının kapandığını bildiren mesaj
} Message;

static _Thread_local char listen_error[256];

static Server* server_of(int64_t handle, const char* operation) {
    if (!handle)
        marlin_rt_panic("tcp.%s: sunucu acik degil (listen basarisiz olmus; once 'ok' alanina bakin)", operation);
    return (Server*)(intptr_t)handle;
}

static Message* message_of(int64_t handle, const char* operation) {
    if (!handle) marlin_rt_panic("tcp.%s: mesaj gecersiz (zaten yanitlanmis olabilir)", operation);
    return (Message*)(intptr_t)handle;
}

static void list_push(ConnList* list, ServerConn* conn) {
    if (list->count == list->capacity) {
        list->capacity = list->capacity ? list->capacity * 2 : 16;
        list->items = checked_realloc(list->items, list->capacity * sizeof *list->items);
    }
    list->items[list->count++] = conn;
}

// i. elemanı çıkarır (sıra önemli değil: sonuncuyla yer değiştirir).
static void list_remove(ConnList* list, size_t i) { list->items[i] = list->items[--list->count]; }

// --- Bağlantı tablosu (conn_lock ile) ---

static size_t table_home(const ConnTable* t, int64_t id) {
    return (size_t)((uint64_t)id * 0x9E3779B97F4A7C15ull >> 16) & (t->capacity - 1);
}

static ServerConn* table_get(const ConnTable* t, int64_t id) {
    if (t->count == 0) return NULL;
    for (size_t i = table_home(t, id);; i = (i + 1) & (t->capacity - 1)) {
        ServerConn* c = t->slots[i];
        if (!c) return NULL;
        if (c->id == id) return c;
    }
}

static void table_insert(ConnTable* t, ServerConn* conn) {
    size_t i = table_home(t, conn->id);
    while (t->slots[i]) i = (i + 1) & (t->capacity - 1);
    t->slots[i] = conn;
}

static void table_put(ConnTable* t, ServerConn* conn) {
    if ((t->count + 1) * 2 > t->capacity) {  // doluluk en fazla yarı
        ConnTable bigger = {checked_calloc((t->capacity ? t->capacity * 2 : 64) * sizeof(ServerConn*)),
                            t->capacity ? t->capacity * 2 : 64, t->count};
        for (size_t i = 0; i < t->capacity; ++i)
            if (t->slots[i]) table_insert(&bigger, t->slots[i]);
        free(t->slots);
        *t = bigger;
    }
    table_insert(t, conn);
    t->count += 1;
}

// Silinen yerin ardındaki kayıtlar geri kaydırılır (mezar taşı yok).
static void table_remove(ConnTable* t, int64_t id) {
    if (t->count == 0) return;
    const size_t mask = t->capacity - 1;
    size_t i = table_home(t, id);
    while (t->slots[i] && t->slots[i]->id != id) i = (i + 1) & mask;
    if (!t->slots[i]) return;
    t->slots[i] = NULL;
    t->count -= 1;
    for (size_t j = (i + 1) & mask; t->slots[j]; j = (j + 1) & mask) {
        const size_t home = table_home(t, t->slots[j]->id);
        // j'deki kayıt, evi (i, j] aralığında değilse boşluğa taşınır.
        const int between = i <= j ? (i < home && home <= j) : (i < home || home <= j);
        if (!between) {
            t->slots[i] = t->slots[j];
            t->slots[j] = NULL;
            i = j;
        }
    }
}

// --- Çıkış (conn_lock ile) ---

// Çıkış tamponundakileri beklemeden gönderir. Hata olursa bağlantı bozulur (0).
static int flush_output(ServerConn* conn, double now) {
    Buffer* b = &conn->out;
    while (b->length > 0) {
        const int64_t n = mr_socket_send_some(conn->fd, buffer_begin(b), b->length);
        if (n == MR_SEND_ERROR) {
            conn->broken = 1;
            return 0;
        }
        if (n == 0) break;
        buffer_consume(b, (size_t)n);
        conn->out_progress = now;
    }
    return !conn->broken;
}

// Veriyi göndermeden çıkış tamponuna ekler. Sınır aşılırsa bağlantı bozulur (0).
static int append_output(Server* server, ServerConn* conn, const char* data, size_t length) {
    if (conn->broken) return 0;
    if (conn->out.length + length > server->max_output) {
        // İstemci okumuyor: bağlantı kapanacak, bekleyenler atılır.
        conn->broken = 1;
        free(conn->out.data);
        conn->out = (Buffer){0};
        return 0;
    }
    if (conn->out.length == 0) conn->out_progress = mr_monotonic_seconds();
    buffer_reserve(&conn->out, length);
    memcpy(conn->out.data + conn->out.start + conn->out.length, data, length);
    conn->out.length += length;
    return 1;
}

// Veriyi bağlantının çıkışına yazar: önce (bekleyenlerin ardından) doğrudan
// sokete, sığmayanı çıkış tamponuna. Bağlantı bozuksa ya da bozulursa 0.
static int write_output(Server* server, ServerConn* conn, const char* data, size_t length) {
    if (conn->broken) return 0;
    if (conn->out.length > 0) {
        // Önce bekleyenler gitmeli (sıra): ekle, gönderebildiğini gönder.
        if (!append_output(server, conn, data, length)) return 0;
        return flush_output(conn, mr_monotonic_seconds());
    }
    while (length > 0) {
        const int64_t n = mr_socket_send_some(conn->fd, data, length);
        if (n == MR_SEND_ERROR) {
            conn->broken = 1;
            return 0;
        }
        if (n == 0) break;
        data += n;
        length -= (size_t)n;
    }
    if (length == 0) return 1;
    return append_output(server, conn, data, length);
}

// Bağlantının tamponunda tamamlanmış bir mesaj daha var mı? (Mesajın sahibi
// çağırır: bağlantı o sırada next'te değildir.)
static int more_input(const Server* server, ServerConn* conn) {
    if (conn->in.length == 0) return 0;
    if (server->raw) return 1;
    return memchr(buffer_begin(&conn->in), '\n', conn->in.length) != NULL;
}

// Bağlantıyı kapatmadan önce bekleyen çıkışı en fazla `deadline` anına kadar
// gönderir (beklerken kilit tutulmaz). Bağlantının sahibi çağırır.
static void drain_output(Server* server, ServerConn* conn, double deadline) {
    for (;;) {
        mr_mutex_lock(&server->conn_lock);
        const int ok = flush_output(conn, mr_monotonic_seconds());
        const size_t pending = conn->out.length;
        mr_mutex_unlock(&server->conn_lock);
        if (!ok || pending == 0) return;
        const double left = deadline - mr_monotonic_seconds();
        if (left <= 0) return;
        mr_pollfd p = {conn->fd, MR_POLL_OUT, 0};
        if (mr_poll(&p, 1, (int)(left * 1000) + 1) < 0) return;
    }
}

static void wake_next(Server* server) { mr_socket_send_all(server->wake[1], "x", 1, 0); }

// next poll'da bekliyorsa uyandırır (bir bekleyiş için bir kez). next, poll'a
// girmeden önce returned_lock ile geri verilenlere ve kapananlara bakar ve
// polling'i işaretler; bağlantıların çıkışlarına da ondan sonra bakar. Bu
// yüzden geri verme, kapanma ya da çıkış bekleyişten önceyse next onu görür,
// sonraysa bu fonksiyon polling'i görüp uyandırır.
static void wake_if_polling(Server* server) {
    mr_mutex_lock(&server->returned_lock);
    const int wake = server->polling && !server->wake_sent;
    if (wake) server->wake_sent = 1;
    mr_mutex_unlock(&server->returned_lock);
    if (wake) wake_next(server);
}

// Bağlantıyı kapatır ve kapanmasını bildirilecekler arasına koyar. Bekleyen
// çıkış atılır (önce gönderilmesi gerekiyorsa: drain_output).
static void close_server_conn(Server* server, ServerConn* conn) {
    mr_mutex_lock(&server->conn_lock);
    table_remove(&server->table, conn->id);  // artık push alamaz
    mr_mutex_unlock(&server->conn_lock);
    mr_socket_close(conn->fd);
    free(conn->in.data);
    free(conn->out.data);
    mr_mutex_lock(&server->returned_lock);
    if (server->closed_count == server->closed_capacity) {
        server->closed_capacity = server->closed_capacity ? server->closed_capacity * 2 : 16;
        server->closed_ids = checked_realloc(server->closed_ids, server->closed_capacity * sizeof *server->closed_ids);
    }
    server->closed_ids[server->closed_count++] = conn->id;
    mr_mutex_unlock(&server->returned_lock);
    free(conn);
}

static Message* new_message(Server* server, ServerConn* conn, int64_t id, int64_t data, int closed) {
    Message* m = checked_calloc(sizeof *m);
    m->server = server;
    m->conn = conn;
    m->id = id;
    m->data = data;
    m->closed = closed;
    return m;
}

typedef enum { TAKE_NONE, TAKE_READY, TAKE_REJECT } TakeResult;

// Bağlantının tamponunda tamamlanmış bir mesaj var mı? READY: `*data` doldu;
// REJECT: satır çok uzun (bağlantı kapanmalı); NONE: daha çok bayt gerekiyor.
static TakeResult take_message(Server* server, ServerConn* conn, int64_t* data) {
    Buffer* b = &conn->in;
    if (b->length == 0) return TAKE_NONE;
    if (server->raw) {
        const size_t n = b->length < RAW_CHUNK ? b->length : RAW_CHUNK;
        *data = marlin_rt_str_new(buffer_begin(b), (int64_t)n);
        buffer_consume(b, n);
        return TAKE_READY;
    }
    const int64_t end = find_newline(b, &conn->scanned);
    if (end >= 0) {
        conn->scanned = 0;
        *data = take_line(b, (size_t)end, (size_t)end + 1);
        return TAKE_READY;
    }
    if (b->length > server->max_line) return TAKE_REJECT;
    if (conn->eof) {
        // Son satır: satır sonu olmadan bitmiş.
        conn->scanned = 0;
        const size_t n = b->length;
        *data = take_line(b, n, n);
        return TAKE_READY;
    }
    return TAKE_NONE;
}

static void accept_connections(Server* server, double now) {
    while (server->open.count < MAX_CONNECTIONS) {
        int transient = 0;
        mr_socket fd = mr_tcp_accept(server->listener, &transient);
        if (fd == MR_NO_SOCKET) {
            if (transient == MR_ACCEPT_NONE) return;
            if (transient == MR_ACCEPT_EXHAUSTED) {
                // Tanıtıcı ya da bellek bir an için tükendi; bekleyenler sonra alınır.
                mr_sleep_seconds(0.01);
                return;
            }
            char reason[200];
            mr_socket_error_text(reason, sizeof reason);
            marlin_rt_panic("tcp: baglanti kabul edilemedi (%s)", reason);
        }
        mr_socket_set_nonblocking(fd);
        mr_socket_set_nodelay(fd);
        ServerConn* conn = checked_calloc(sizeof *conn);
        conn->fd = fd;
        conn->id = ++server->last_id;
        conn->last_activity = now;
        mr_socket_peer_text(fd, conn->peer, sizeof conn->peer);
        mr_mutex_lock(&server->conn_lock);
        table_put(&server->table, conn);
        mr_mutex_unlock(&server->conn_lock);
        list_push(&server->open, conn);
    }
}

// Geri verilen bağlantılar bekleyenlere katılır. Bildirilecek bir kapanma
// varsa onu döndürür (yoksa 0).
static int64_t collect_returned(Server* server) {
    int64_t closed = 0;
    mr_mutex_lock(&server->returned_lock);
    for (size_t i = 0; i < server->returned.count; ++i) list_push(&server->open, server->returned.items[i]);
    server->returned.count = 0;
    if (server->closed_count > 0) {
        closed = server->closed_ids[0];
        memmove(server->closed_ids, server->closed_ids + 1, (server->closed_count - 1) * sizeof *server->closed_ids);
        server->closed_count -= 1;
    }
    mr_mutex_unlock(&server->returned_lock);
    return closed;
}

static int64_t start_server(const char* host, int32_t port, int32_t or_die) {
    listen_error[0] = '\0';
    if (port < 0 || port > 65535) {
        snprintf(listen_error, sizeof listen_error, "gecersiz port: %d (0..65535 olmali)", port);
    } else {
        char reason[200];
        mr_socket fd = mr_tcp_listen_on(host, port, 512, reason, sizeof reason);
        if (fd != MR_NO_SOCKET) {
            Server* server = checked_calloc(sizeof *server);
            if (!mr_socket_pair(server->wake)) marlin_rt_panic("tcp: sunucu icin kaynak ayrilamadi");
            server->listener = fd;
            server->max_line = DEFAULT_MAX_LINE;
            server->max_output = DEFAULT_MAX_OUTPUT;
            mr_socket_set_nonblocking(fd);
            mr_socket_set_nonblocking(server->wake[0]);
            mr_socket_set_nonblocking(server->wake[1]);
            mr_mutex_init(&server->next_lock);
            mr_mutex_init(&server->returned_lock);
            mr_mutex_init(&server->conn_lock);
            return (int64_t)(intptr_t)server;
        }
        if (host && *host)
            snprintf(listen_error, sizeof listen_error, "%s:%d dinlenemedi: %s", host, port, reason);
        else
            snprintf(listen_error, sizeof listen_error, "port %d dinlenemedi: %s", port, reason);
    }
    if (or_die) marlin_rt_panic("tcp: %s", listen_error);
    return 0;
}

// `host` adresinde (boşsa bütün arayüzlerde) `port`u dinler. Başarısızsa 0
// döner (sebebi: listen_error); or_die ise programı mesajla durdurur.
int64_t marlin_tcp_listen(int64_t host, int32_t port, int32_t or_die) {
    return start_server(marlin_rt_str_data(host), port, or_die);
}

int64_t marlin_tcp_listen_error(void) { return marlin_rt_str_from_text(listen_error); }

int32_t marlin_tcp_port(int64_t handle) { return mr_socket_local_port(server_of(handle, "port")->listener); }

void marlin_tcp_set_raw(int64_t handle, int32_t raw) { server_of(handle, "set_raw")->raw = raw != 0; }

void marlin_tcp_set_max_line(int64_t handle, int64_t bytes) {
    Server* server = server_of(handle, "set_max_line");
    if (bytes <= 0) marlin_rt_panic("tcp.set_max_line: en uzun satir pozitif olmali (%lld)", (long long)bytes);
    server->max_line = (size_t)bytes;
}

void marlin_tcp_set_max_output(int64_t handle, int64_t bytes) {
    Server* server = server_of(handle, "set_max_output");
    if (bytes <= 0) marlin_rt_panic("tcp.set_max_output: sinir pozitif olmali (%lld)", (long long)bytes);
    mr_mutex_lock(&server->conn_lock);
    server->max_output = (size_t)bytes;
    mr_mutex_unlock(&server->conn_lock);
}

void marlin_tcp_set_idle_timeout(int64_t handle, double seconds) {
    Server* server = server_of(handle, "set_idle_timeout");
    if (seconds < 0) marlin_rt_panic("tcp.set_idle_timeout: sure negatif olamaz (%g)", seconds);
    server->idle_timeout = seconds;
}

// Sıradaki mesajı bekler (bkz. SUNUCU). `wait` > 0 ise en fazla o kadar
// saniye bekler; mesaj gelmezse 0 döner.
static int64_t next_message(Server* server, double wait) {
    const double give_up = wait > 0 ? mr_monotonic_seconds() + wait : 0;
    mr_mutex_lock(&server->next_lock);
    ConnList* open = &server->open;
    mr_pollfd small[64];
    mr_pollfd* fds = small;
    size_t fdsCapacity = 64;
    Message* result = NULL;

    while (!result) {
        const int64_t closed = collect_returned(server);
        if (closed) {
            result = new_message(server, NULL, closed, marlin_rt_str_new("", 0), 1);
            break;
        }
        const double now = mr_monotonic_seconds();

        // 1) Tamponunda tamamlanmış mesaj olan bağlantı — ya da kapanan /
        //    süresi dolan bağlantı.
        double nearest = -1;
        for (size_t i = 0; i < open->count && !result;) {
            ServerConn* conn = open->items[i];
            mr_mutex_lock(&server->conn_lock);
            if (conn->out.length > 0 && now >= conn->out_progress + SEND_TIMEOUT_SECONDS) {
                // Biriktirilmiş (henüz gönderilmeye çalışılmamış) yanıtlar
                // olabilir: kapatmadan önce bir kez gönderilmeye çalışılır.
                flush_output(conn, now);
            }
            const size_t pending = conn->out.length;
            const int broken = conn->broken;
            const double stall = conn->out_progress + SEND_TIMEOUT_SECONDS;
            mr_mutex_unlock(&server->conn_lock);
            if (broken || (pending > 0 && now >= stall)) {
                list_remove(open, i);
                close_server_conn(server, conn);
                continue;
            }
            if (pending > 0 && (nearest < 0 || stall < nearest)) nearest = stall;
            // Çıkışı birikmiş bağlantının yeni mesajı verilmez (geri basınç).
            if (pending <= OUTPUT_HIGH_WATER) {
                int64_t data = 0;
                const TakeResult taken = take_message(server, conn, &data);
                if (taken == TAKE_READY) {
                    list_remove(open, i);
                    result = new_message(server, conn, conn->id, data, 0);
                    break;
                }
                if (taken == TAKE_REJECT) {
                    list_remove(open, i);
                    close_server_conn(server, conn);
                    continue;
                }
            }
            // İstemci yazmayı bitirdi ve verecek mesaj kalmadı: çıkışı
            // gönderilince kapanır.
            if (conn->eof && conn->in.length == 0 && pending == 0) {
                list_remove(open, i);
                close_server_conn(server, conn);
                continue;
            }
            if (server->idle_timeout > 0) {
                const double deadline = conn->last_activity + server->idle_timeout;
                if (now >= deadline) {
                    list_remove(open, i);
                    close_server_conn(server, conn);
                    continue;
                }
                if (nearest < 0 || deadline < nearest) nearest = deadline;
            }
            ++i;
        }
        if (result) break;
        // Bu turda kapanan ya da bu arada geri verilen bağlantı varsa önce
        // onlara bakılır; yoksa poll'da beklenecek (polling işaretlenir: bundan
        // sonra geri verilen / kapanan / çıkışı olan bağlantı next'i uyandırır).
        mr_mutex_lock(&server->returned_lock);
        const int busy = server->closed_count > 0 || server->returned.count > 0;
        if (!busy) server->polling = 1;
        mr_mutex_unlock(&server->returned_lock);
        if (busy) continue;

        // 2) Uyandırma soketi, dinleyen soket ve bağlantılar birlikte beklenir.
        const size_t count = 2 + open->count;
        if (count > fdsCapacity) {
            fdsCapacity = count * 2;
            if (fds != small) free(fds);
            fds = malloc(fdsCapacity * sizeof *fds);
            if (!fds) marlin_rt_panic("tcp: bellek yetersiz");
        }
        fds[0] = (mr_pollfd){server->wake[0], MR_POLL_IN, 0};
        // (Bağlantı sınırındayken yeni bağlantılar kabul edilmez; işletim
        // sisteminin kuyruğunda beklerler.)
        fds[1] = (mr_pollfd){server->listener, open->count < MAX_CONNECTIONS ? MR_POLL_IN : 0, 0};
        int again = 0;
        mr_mutex_lock(&server->conn_lock);
        for (size_t i = 0; i < open->count; ++i) {
            const ServerConn* conn = open->items[i];
            short events = 0;
            if (!conn->eof && conn->out.length <= OUTPUT_HIGH_WATER) events |= MR_POLL_IN;
            if (conn->out.length > 0) events |= MR_POLL_OUT;
            // Beklenecek bir şeyi kalmayan (yazmayı bitirmiş, çıkışı da
            // başka iş parçacığında gönderilmiş) bağlantı: 1. adımda kapanır.
            if (events == 0 || conn->broken) again = 1;
            fds[2 + i] = (mr_pollfd){conn->fd, events, 0};
        }
        mr_mutex_unlock(&server->conn_lock);
        const int expired = give_up > 0 && now >= give_up;  // süre doldu: mesaj yok
        if (!again && !expired) {
            if (give_up > 0 && (nearest < 0 || give_up < nearest)) nearest = give_up;
            const int timeout = nearest < 0 ? -1 : poll_ms(nearest, now) + 1;
            if (mr_poll(fds, count, timeout) < 0) {
                char reason[200];
                mr_socket_error_text(reason, sizeof reason);
                marlin_rt_panic("tcp: poll basarisiz (%s)", reason);
            }
        }
        mr_mutex_lock(&server->returned_lock);
        server->polling = 0;
        server->wake_sent = 0;
        mr_mutex_unlock(&server->returned_lock);
        if (again) continue;
        if (expired) break;
        if (fds[0].revents & MR_POLL_IN) {
            // Uyandırma baytları (geç gelen bir bayt sonraki poll'u bir kez erken bitirir).
            char drain[64];
            while (mr_socket_recv(server->wake[0], drain, sizeof drain) > 0) {}
        }

        const double after = mr_monotonic_seconds();
        // Bağlantılar (sondan başa: kapananlar listeden çıkarılırken sıra bozulmasın)
        const size_t polled = open->count;
        for (size_t i = polled; i-- > 0;) {
            const short revents = fds[2 + i].revents;
            ServerConn* conn = open->items[i];
            if ((fds[2 + i].events & MR_POLL_OUT) && (revents & (MR_POLL_OUT | MR_POLL_ERR))) {
                mr_mutex_lock(&server->conn_lock);
                const int ok = flush_output(conn, after);
                mr_mutex_unlock(&server->conn_lock);
                if (!ok) {
                    list_remove(open, i);
                    close_server_conn(server, conn);
                    continue;
                }
            }
            if (!(fds[2 + i].events & MR_POLL_IN) || !(revents & (MR_POLL_IN | MR_POLL_ERR))) continue;
            // Satır kipinde tampon en uzun satırı biraz aşınca okuma durur
            // (take_message reddeder); ham kipte bir mesaj kadar.
            const size_t limit = server->raw ? RAW_CHUNK : server->max_line + 1;
            const int64_t n = buffer_receive(&conn->in, conn->fd, limit);
            if (n > 0) {
                conn->last_activity = after;
            } else if (n == 0) {
                conn->eof = 1;  // tampondakiler verilir, sonra kapanır
            } else if (n == MR_RECV_ERROR) {
                list_remove(open, i);
                close_server_conn(server, conn);
            }
        }
        if (fds[1].revents & MR_POLL_IN) accept_connections(server, after);
    }
    if (fds != small) free(fds);
    mr_mutex_unlock(&server->next_lock);
    return (int64_t)(intptr_t)result;
}

int64_t marlin_tcp_next(int64_t handle) { return next_message(server_of(handle, "next"), 0); }

int64_t marlin_tcp_next_timeout(int64_t handle, double seconds) {
    Server* server = server_of(handle, "next_timeout");
    if (!(seconds > 0)) marlin_rt_panic("tcp.next_timeout: sure pozitif olmali (%g)", seconds);
    return next_message(server, seconds);
}

int64_t marlin_tcp_message_conn(int64_t m) { return message_of(m, "next")->id; }
int32_t marlin_tcp_message_closed(int64_t m) { return message_of(m, "next")->closed; }

// Mesajın metni: her çağrıda aynı string (sayacı artırılır).
int64_t marlin_tcp_message_data(int64_t m) {
    Message* message = message_of(m, "next");
    marlin_str_retain(message->data);
    return message->data;
}

int64_t marlin_tcp_message_peer(int64_t m) {
    Message* message = message_of(m, "remote");
    return marlin_rt_str_from_text(message->conn ? message->conn->peer : "");
}

// Bağlantıyı sunucuya geri verir ve next'i uyandırır.
static void give_back(Server* server, ServerConn* conn) {
    conn->last_activity = mr_monotonic_seconds();  // (boşta kalma süresi yeniden başlar)
    mr_mutex_lock(&server->returned_lock);
    list_push(&server->returned, conn);
    mr_mutex_unlock(&server->returned_lock);
    wake_if_polling(server);
}

static void free_message(Message* m) {
    marlin_str_release(m->data);
    free(m);
}

// Yanıtı bağlantının çıkışına yazar (beklemez), bağlantıyı sunucuya geri
// verir ve mesajı bırakır. Gönderilemezse bağlantı kapanır. Kapanma mesajına
// yanıt gönderilmez.
void marlin_tcp_reply(int64_t handle, int64_t data) {
    Message* m = message_of(handle, "reply");
    Server* server = m->server;
    ServerConn* conn = m->conn;
    free_message(m);
    if (!conn) return;
    const size_t length = (size_t)marlin_str_len(data);
    // Sırada bekleyen mesaj varsa yanıt birikir (o mesajların yanıtlarıyla
    // birlikte gider); yoksa birikenlerle birlikte hemen gönderilir.
    const int cork = length > 0 && more_input(server, conn);
    mr_mutex_lock(&server->conn_lock);
    int ok;
    if (length == 0) ok = !conn->broken;
    else if (cork) ok = append_output(server, conn, marlin_rt_str_data(data), length);
    else ok = write_output(server, conn, marlin_rt_str_data(data), length);
    mr_mutex_unlock(&server->conn_lock);
    if (!ok) {
        close_server_conn(server, conn);
        wake_if_polling(server);
        return;
    }
    give_back(server, conn);
}

// Yanıt göndermeden bağlantıyı geri verir; drop ise bağlantıyı kapatır.
void marlin_tcp_done(int64_t handle, int32_t drop) {
    Message* m = message_of(handle, "done");
    Server* server = m->server;
    ServerConn* conn = m->conn;
    free_message(m);
    if (!conn) return;
    if (drop) {
        // Önceki yanıtlardan ve push'lardan bekleyenler gönderilir.
        drain_output(server, conn, mr_monotonic_seconds() + SEND_TIMEOUT_SECONDS);
        close_server_conn(server, conn);
        wake_if_polling(server);
        return;
    }
    give_back(server, conn);
}

// Mesaj beklemeden `id` numaralı bağlantıya gönderir (bkz. SUNUCU, push).
// Bağlantı açık değilse ya da gönderim başarısızsa 0.
int32_t marlin_tcp_push(int64_t handle, int64_t id, int64_t data) {
    Server* server = server_of(handle, "push");
    const size_t length = (size_t)marlin_str_len(data);
    int ok = 0, wake = 0;
    mr_mutex_lock(&server->conn_lock);
    ServerConn* conn = table_get(&server->table, id);
    if (conn) {
        ok = length > 0 ? write_output(server, conn, marlin_rt_str_data(data), length) : !conn->broken;
        // Bekleyen çıkışı ya da bozulan bağlantıyı next görmeli.
        wake = !ok || conn->out.length > 0;
    }
    mr_mutex_unlock(&server->conn_lock);
    if (wake) wake_if_polling(server);
    return ok;
}

// Sunucuyu kapatır: bekleyen bağlantılar kapanır. Yanıtlanmamış mesajı olan
// bağlantılar program onları yanıtlayınca serbest kalır; bu yüzden close,
// bütün mesajlar yanıtlandıktan sonra çağrılmalıdır.
void marlin_tcp_close_server(int64_t handle) {
    if (!handle) return;
    Server* server = (Server*)(intptr_t)handle;
    collect_returned(server);
    // Bekleyen yanıtlar ve push'lar gönderilir (hepsi için en fazla 30 saniye).
    const double deadline = mr_monotonic_seconds() + SEND_TIMEOUT_SECONDS;
    for (size_t i = 0; i < server->open.count; ++i) drain_output(server, server->open.items[i], deadline);
    for (size_t i = 0; i < server->open.count; ++i) {
        mr_socket_close(server->open.items[i]->fd);
        free(server->open.items[i]->in.data);
        free(server->open.items[i]->out.data);
        free(server->open.items[i]);
    }
    free(server->open.items);
    free(server->table.slots);
    free(server->returned.items);
    free(server->closed_ids);
    mr_socket_close(server->listener);
    mr_socket_close(server->wake[0]);
    mr_socket_close(server->wake[1]);
    mr_mutex_destroy(&server->next_lock);
    mr_mutex_destroy(&server->returned_lock);
    mr_mutex_destroy(&server->conn_lock);
    free(server);
}
