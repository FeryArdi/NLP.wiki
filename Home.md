# Natural Language Processing
## Apa Itu Pemrosesan Bahasa Alami (NLP)?
Pemrosesan Bahasa Alami (Natural Language Processing/NLP) adalah teknologi AI yang memungkinkan komputer memahami, menginterpretasikan, dan menghasilkan bahasa manusia dalam bentuk teks maupun suara. NLP menjadi penting karena banyaknya data tidak terstruktur seperti email, pesan teks, media sosial, audio, dan video yang perlu dianalisis untuk memperoleh wawasan bisnis. Sejak eksperimen terjemahan mesin pada 1950-an hingga kebangkitan deep learning pada 2010-an, NLP berkembang pesat dan kini menjadi fondasi chatbot, analisis sentimen, klasifikasi dokumen, serta komunikasi manusia–mesin secara waktu nyata.

Dalam praktik bisnis, NLP digunakan untuk otomatisasi layanan pelanggan (chatbot dan bot suara), analitik sentimen pelanggan, pengolahan dan pengarsipan dokumen, hingga penyuntingan data sensitif. Pendekatan NLP mencakup metode dengan pengawasan (berbasis data berlabel) dan tanpa pengawasan (menemukan pola dari data tak berlabel), serta cabang penting seperti Pemahaman Bahasa Alami (NLU) untuk menafsirkan makna dan Pembuatan Bahasa Alami (NLG) untuk menghasilkan teks yang alami. Kombinasi ini menjadikan NLP kunci keunggulan kompetitif di era AI generatif.

## Contoh Aplikasi NLP di Dunia Nyata
| Aplikasi              | Deskripsi                                           | Dataset Contoh                    |
|----------------------|-----------------------------------------------------|-----------------------------------|
| Sentiment Analysis   | Analisis sentimen ulasan produk/layanan             | IMDB Reviews, Twitter Sentiment  |
| Spam Detection       | Deteksi email/SMS spam                               | SMS Spam Collection              |
| Topic Classification | Klasifikasi berita ke kategori (politik, olahraga) | News Category Dataset            |
| Intent Recognition   | Mengenali maksud pengguna di chatbot                | Banking Chatbot Dataset          |

# Pipeline NLP 
## Tahap 1: EDA untuk Data Teks — Mengenal Karakteristik Dataset

### 🎯 Tujuan EDA untuk Teks
1. Memahami distribusi kelas → apakah dataset balanced atau imbalance?
2. Menganalisis panjang teks → apakah ada outlier teks terlalu panjang/pendek?
3. Mengidentifikasi noise spesifik → HTML tags, emoji, URL, dll
4. Menemukan pola linguistik → kata/frasa dominan per kelas

### 🔍 Metrik EDA Khusus Teks (vs Data Numerik)
| Metrik                              | Tujuan Analisis                                      | Visualisasi Rekomendasi            |
|------------------------------------|------------------------------------------------------|-----------------------------------|
| Distribusi panjang teks (karakter/kata) | Deteksi outlier & keputusan preprocessing            | Histogram dengan hue kelas         |
| Distribusi kelas                   | Pastikan tidak ada class imbalance                   | Count plot / pie chart             |
| Word cloud per kelas               | Identifikasi kata dominan yang membedakan kelas      | Word cloud (positive vs negative)  |
| N-gram analysis                    | Temukan frasa umum (bigram/trigram)                  | Horizontal bar chart               |

**Contoh**

**1. Distribusi Kelas**

<img width="622" height="459" alt="image" src="https://github.com/user-attachments/assets/2d7c5e23-9cd2-41c4-ab02-935e34730e67" />

**2. Panjang Teks**

<img width="315" height="253" alt="image" src="https://github.com/user-attachments/assets/55fc0273-99db-4f39-88d7-bdcc4cbb53f5" />

**3. Word Cloud per Kelas**

<img width="935" height="465" alt="image" src="https://github.com/user-attachments/assets/9165a8f1-ada3-4497-87b0-69c81d80d92d" />
