# Klasifikasi Bidang Penelitian Penulis pada Graf Heterogen Bibliografi Menggunakan Graph Neural Network
Klasifikasi Bidang Penelitian Penulis pada Graf Heterogen Bibliografi DBLP Menggunakan Graph Neural Network
# Klasifikasi Bidang Penelitian Penulis pada Graf Heterogen Bibliografi DBLP

Proyek UAS mata kuliah **Graf Sains Data** (Kelompok 4, kelas 2023B, Universitas Negeri Surabaya).

Proyek ini mengklasifikasikan bidang penelitian penulis (node *Author*) pada graf heterogen bibliografi DBLP menggunakan **Heterogeneous Graph Neural Network (HGNN)** berbasis GraphSAGE, lalu membandingkannya dengan model yang tidak memakai struktur graf.

## Latar belakang singkat

Dari 4.057 penulis pada dataset DBLP, hanya 400 penulis (9,86%) yang berlabel untuk pelatihan, dan fitur penulis sangat sparse (96,40%). Padahal kepakaran penulis tercermin dari jaringan di sekitarnya: paper yang ditulis, term yang digunakan, dan konferensi tempat terbit. Karena itu DBLP dimodelkan sebagai graf heterogen dan diklasifikasikan dengan HGNN untuk mengukur seberapa besar struktur jaringan meningkatkan akurasi.

## Dataset

Dataset **DBLP** dari PyTorch Geometric (`torch_geometric.datasets.DBLP`), berupa graf heterogen dengan 26.128 node dan 4 tipe node.

| Tipe node | Jumlah | Fitur | Sparsity fitur | Keterangan |
|---|---|---|---|---|
| Author | 4.057 | 334 | 96,40% | Bag-of-words kata kunci, node target |
| Paper | 14.328 | 4.231 | 99,84% | |
| Term | 7.723 | 50 | 0% | Nilai kontinu |
| Conference | 20 | tidak ada | - | Diberi *learnable embedding* 20×64 |

| Relasi dasar | Jumlah edge |
|---|---|
| Author – Paper | 19.645 |
| Paper – Term | 85.810 |
| Paper – Conference | 14.328 |

Dataset sudah memuat relasi kebalikannya, sehingga ada 6 tipe relasi terarah.

**Label dan pembagian data** (4 kelas bidang penelitian):

| Kelas | Jumlah | Train | Val | Test |
|---|---|---|---|---|
| Database | 1.197 | 117 | 103 | 977 |
| Data Mining | 745 | 69 | 92 | 584 |
| Artificial Intelligence | 1.109 | 118 | 99 | 892 |
| Information Retrieval | 1.006 | 96 | 106 | 804 |
| **Total** | **4.057** | **400** | **400** | **3.257** |

## Alur penelitian

1. Memuat dataset DBLP dan memeriksa struktur graf.
2. *Data wrangling*: pemeriksaan missing value, label di luar rentang, edge duplikat, node terisolasi, konsistensi relasi, dan validasi `data.validate()`.
3. *Exploratory Network Analysis* (ENA): struktur graf, kepadatan, dan distribusi paper per konferensi.
4. Proyeksi fitur setiap tipe node ke 64 dimensi.
5. *Message passing* dua lapisan (`HeteroConv` + `SAGEConv` untuk 6 relasi), dengan LayerNorm, ReLU, dan dropout 0,5 setelah tiap lapisan.
6. Klasifikasi node Author dengan Linear 64 ke 4 kelas.
7. Pelatihan model dan pemilihan bobot terbaik dengan *early stopping*.
8. Evaluasi pada data uji: Accuracy, Precision, Recall, Macro-F1, dan confusion matrix.

## Model

Tiga model dibandingkan dengan split data, optimizer, dan aturan *early stopping* yang sama:

| Model | Deskripsi |
|---|---|
| MLP | Hanya memakai fitur Author, tanpa struktur graf |
| HGNN tanpa Conference | HGNN dengan node Author, Paper, dan Term |
| **HGNN lengkap** | HGNN dengan seluruh tipe node, termasuk Conference |

Arsitektur HGNN:

- Proyeksi fitur: Linear 334 / 4.231 / 50 ke 64 dimensi; Conference memakai embedding 20×64.
- Dua lapisan message passing: `HeteroConv` dengan `SAGEConv` untuk setiap 6 relasi (agregasi *sum*).
- Setelah tiap lapisan: LayerNorm, ReLU, dan dropout 0,5.
- Classifier: Linear 64 ke 4 kelas, hanya pada node Author.
- Total 397.188 parameter.

Pengaturan pelatihan: *cross entropy* pada 400 Author berlabel, Adam (learning rate 0,005, weight decay 0,001), maksimal 200 epoch, *early stopping* dengan patience 30 pada Macro-F1 validasi, dan bobot terbaik dikembalikan setelah pelatihan. Seed: `torch.manual_seed(42)`.

## Hasil

Evaluasi pada data uji (3.257 Author):

| Model | Accuracy | Precision | Recall | Macro-F1 |
|---|---|---|---|---|
| MLP | 0,7869 | 0,7841 | 0,7726 | 0,7766 |
| HGNN tanpa Conference | 0,8278 | 0,8227 | 0,8136 | 0,8166 |
| **HGNN lengkap** | **0,9380** | **0,9358** | **0,9278** | **0,9311** |

Kenaikan Macro-F1: +0,0400 dari struktur graf (MLP ke HGNN tanpa Conference), +0,1145 dari penambahan node Conference, dan +0,1545 total dibanding MLP.

F1-score per bidang penelitian (data uji):

| Kelas | MLP | HGNN tanpa Conference | HGNN lengkap |
|---|---|---|---|
| Database | 0,8329 | 0,8707 | 0,9569 |
| Data Mining | 0,6961 | 0,7254 | 0,8695 |
| Artificial Intelligence | 0,7757 | 0,8310 | 0,9541 |
| Information Retrieval | 0,8018 | 0,8391 | 0,9438 |

Pelatihan HGNN lengkap berhenti di epoch 42, dengan bobot terbaik pada **epoch 12** (Macro-F1 validasi 0,9336). Setelah epoch 12, Macro-F1 latih naik hingga 1,0 sementara loss validasi naik dari 0,2312 ke 0,3928, tanda model mulai menghafal data latih. Karena itu bobot epoch 12 yang dipakai.

### Temuan utama

- Struktur jaringan meningkatkan Macro-F1 dari 0,7766 (MLP) menjadi 0,9311 (HGNN lengkap).
- Node Conference memberi kenaikan terbesar di antara komponen yang diuji (+0,1145). Ablasi untuk node Term dan Paper belum dilakukan.
- Dengan sekitar 10% label, 3.257 Author uji terklasifikasi dengan akurasi 93,8%.
- Data Mining adalah kelas tersulit (F1 0,8695) dan paling sering keliru sebagai Database (50 Author); kelas ini hanya memiliki 69 sampel latih.

## Cara menjalankan

1. Buka notebook `UAS_GSD_23B_KELOMPOK_4.ipynb` di Google Colab atau Jupyter.
2. Pasang dependensi (sudah ada di sel pertama notebook):

   ```bash
   pip install torch torch_geometric scikit-learn pandas numpy matplotlib
   ```

3. Jalankan seluruh sel secara berurutan. Dataset DBLP akan diunduh otomatis ke `./data/DBLP`.

## Struktur repositori

```
.
├── UAS_GSD_23B_KELOMPOK_4.ipynb   # kode program, visualisasi, dan evaluasi
├── Laporan_GSD_KEL4_23B.docx      # laporan akhir
└── README.md
```

## Pengembangan lanjutan

- Ablasi lanjutan dengan menghapus node Term atau Paper.
- Perbandingan dengan arsitektur lain: GAT, HAN, dan HGT.

## Anggota Kelompok 4 (2023B)

| Nama | NIM |
|---|---|
| Ardina Shaifa Ramadhany | 23031554027 |
| Nani Fitria Ramadhani | 23031554013 |
| Sheira En Nadia | 23031554041 |
| Salsabila Rinita Candraningtyas | 23031554179 |
| Alya' Hikmatul Rizkia | 23031554229 |

## Referensi

Daftar pustaka lengkap ada di laporan akhir.
