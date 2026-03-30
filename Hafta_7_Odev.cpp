#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <algorithm>
#include <omp.h>

#define SIGNAL_SIZE 1000000 // 1 Milyon eleman
#define MASK_SIZE 7         // 7 elemanlı Blur maskesi

// Önbellek (Cache) dostu bölme boyutu
// L1 Cache'e sığacak şekilde ayarlanmıştır (Örn: 1024 eleman * 4 byte = 4KB)
#define TILE_SIZE 1024 

using namespace std;

// Verim (Throughput) Hesaplama Fonksiyonu
void printThroughput(string method, double time_sec) {
    // İşlenen veri: Sinyal okuma + Sonuç yazma 
    // Toplam Bayt = (1,000,000 float okuma + 1,000,000 float yazma) * 4 bayt = ~8 MB
    double total_bytes = 2.0 * SIGNAL_SIZE * sizeof(float);
    double mb_per_sec = (total_bytes / time_sec) / (1024.0 * 1024.0);

    cout << "[" << method << "] Gecen Sure: " << time_sec << " saniye" << endl;
    cout << "[" << method << "] Verim (Throughput): " << mb_per_sec << " MB/sec\n" << endl;
}

int main() {
    cout << "--- 1D Konvolsiyon Islemi Basliyor ---\n" << endl;

    // 1. Veri Hazırlığı
    vector<float> signal(SIGNAL_SIZE);
    vector<float> result_omp_standard(SIGNAL_SIZE, 0.0f);
    vector<float> result_omp_tiled(SIGNAL_SIZE, 0.0f);
    vector<float> mask(MASK_SIZE, 1.0f / MASK_SIZE); // 7 elemanlı Blur maskesi

    // Sinyal dizisini rastgele sayılarla doldur
    for (int i = 0; i < SIGNAL_SIZE; i++) {
        signal[i] = static_cast<float>(rand()) / RAND_MAX;
    }

    int half_mask = MASK_SIZE / 2;

    // =========================================================================
    // GÖREV A: Standart OpenMP + SIMD (Tüm Öğrenciler İçin Zorunlu)
    // =========================================================================
    cout << "-> Gorev A: Standart OpenMP Islemi Basliyor..." << endl;

    double start_omp = omp_get_wtime();

#pragma omp parallel for 
    for (int i = half_mask; i < SIGNAL_SIZE - half_mask; i++) {
        float sum = 0.0f;

#pragma omp simd 
        for (int j = -half_mask; j <= half_mask; j++) {
            sum += signal[i + j] * mask[j + half_mask];
        }
        result_omp_standard[i] = sum;
    }

    double end_omp = omp_get_wtime();
    printThroughput("Standart OpenMP + SIMD", end_omp - start_omp);


    // =========================================================================
    // GÖREV C (Alternatif): Gelişmiş OpenMP (Cache Tiling / Blocking)
    // =========================================================================
    cout << "-> Gorev C (Alternatif): L1 Cache Dostu OpenMP (Tiling) Basliyor..." << endl;

    double start_tiled = omp_get_wtime();

    // Veriyi Cache'e sığacak küçük bloklara (Tile) bölüyoruz
#pragma omp parallel for 
    for (int t = half_mask; t < SIGNAL_SIZE - half_mask; t += TILE_SIZE) {

        // Bloğun bitiş noktasını belirliyoruz (Dizi sınırını aşmamak için)
        int end = min(t + TILE_SIZE, SIGNAL_SIZE - half_mask);

        // Sadece L1 Cache'e yüklenmiş olan bu küçük blok üzerinde çalışıyoruz
        for (int i = t; i < end; i++) {
            float sum = 0.0f;

#pragma omp simd 
            for (int j = -half_mask; j <= half_mask; j++) {
                sum += signal[i + j] * mask[j + half_mask];
            }
            result_omp_tiled[i] = sum;
        }
    }

    double end_tiled = omp_get_wtime();
    printThroughput("Gelismis OpenMP (Cache Tiling)", end_tiled - start_tiled);

    // =========================================================================
    // Doğrulama Kontrolü
    // =========================================================================
    bool isValid = true;
    for (int i = half_mask; i < SIGNAL_SIZE - half_mask; i++) {
        if (abs(result_omp_standard[i] - result_omp_tiled[i]) > 1e-5) {
            isValid = false;
            break;
        }
    }

    if (isValid) {
        cout << "Basarili: Iki yontemin sonuclari %100 eslesiyor!" << endl;
    }
    else {
        cout << "HATA: Sonuclar farkli!" << endl;
    }

    return 0;
}