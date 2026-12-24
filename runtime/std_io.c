// std.io — klavyeden okuma ve satır sonu eklemeden yazma (bkz. std/io.marl).

#include "marlin_rt.h"
#include "platform.h"

// Okumadan önce bekleyen çıktı yazılır: kullanıcı, cevap vereceği soruyu görmeli.
int64_t marlin_io_read_line(void) {
    fflush(stdout);
    return marlin_rt_read_line(stdin);
}

int32_t marlin_io_eof(void) {
    fflush(stdout);
    return marlin_rt_at_eof(stdin);
}

// print'ten farkı: satır sonu eklemez.
void marlin_io_write(int64_t text) {
    mr_lock_stream(stdout);
    fwrite(marlin_rt_str_data(text), 1, (size_t)marlin_str_len(text), stdout);
    mr_unlock_stream(stdout);
}

// Bekleyen çıktıyı hemen yazar. Çıktı bir dosyaya ya da boruya gidiyorsa
// print'ler tamponda bekler; sürekli çıktı üreten program (ör. olay izleyen
// bir istemci) her satırdan sonra flush çağırır.
void marlin_io_flush(void) {
    mr_lock_stream(stdout);
    fflush(stdout);
    mr_unlock_stream(stdout);
}
