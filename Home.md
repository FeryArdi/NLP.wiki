# Natural Language Processing
## Apa Itu Pemrosesan Bahasa Alami (NLP)?
Pemrosesan Bahasa Alami (Natural Language Processing/NLP) adalah teknologi AI yang memungkinkan komputer memahami, menginterpretasikan, dan menghasilkan bahasa manusia dalam bentuk teks maupun suara. NLP menjadi penting karena banyaknya data tidak terstruktur seperti email, pesan teks, media sosial, audio, dan video yang perlu dianalisis untuk memperoleh wawasan bisnis. Sejak eksperimen terjemahan mesin pada 1950-an hingga kebangkitan deep learning pada 2010-an, NLP berkembang pesat dan kini menjadi fondasi chatbot, analisis sentimen, klasifikasi dokumen, serta komunikasi manusia–mesin secara waktu nyata.

Dalam praktik bisnis, NLP digunakan untuk otomatisasi layanan pelanggan (chatbot dan bot suara), analitik sentimen pelanggan, pengolahan dan pengarsipan dokumen, hingga penyuntingan data sensitif. Pendekatan NLP mencakup metode dengan pengawasan (berbasis data berlabel) dan tanpa pengawasan (menemukan pola dari data tak berlabel), serta cabang penting seperti Pemahaman Bahasa Alami (NLU) untuk menafsirkan makna dan Pembuatan Bahasa Alami (NLG) untuk menghasilkan teks yang alami. Kombinasi ini menjadikan NLP kunci keunggulan kompetitif di era AI generatif.

### Contoh Aplikasi NLP di Dunia Nyata
| Aplikasi              | Deskripsi                                           | Dataset Contoh                    |
|----------------------|-----------------------------------------------------|-----------------------------------|
| Sentiment Analysis   | Analisis sentimen ulasan produk/layanan             | IMDB Reviews, Twitter Sentiment  |
| Spam Detection       | Deteksi email/SMS spam                               | SMS Spam Collection              |
| Topic Classification | Klasifikasi berita ke kategori (politik, olahraga) | News Category Dataset            |
| Intent Recognition   | Mengenali maksud pengguna di chatbot                | Banking Chatbot Dataset          |

## Pipeline NLP 
## Tahap 1: EDA untuk Data Teks — Mengenal Karakteristik Dataset

### 🎯 Tujuan EDA untuk Teks
1. Memahami distribusi kelas → apakah dataset balanced atau imbalance?
2. Menganalisis panjang teks → apakah ada outlier teks terlalu panjang/pendek?
3. Mengidentifikasi noise spesifik → HTML tags, emoji, URL, dll
4. Menemukan pola linguistik → kata/frasa dominan per kelas

### 🔍 Metrik EDA Khusus Teks vs Data Numerik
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

**3. Sample teks mentah**

<img width="935" height="465" alt="image" src="https://github.com/user-attachments/assets/9165a8f1-ada3-4497-87b0-69c81d80d92d" />

## Tahap 2: Text Preprocessing

Teks mentah mengandung noise yang mengganggu model:

| Teks Asli                                           | Jenis Noise                                  | Setelah Processing            |
|----------------------------------------------------|----------------------------------------------|-------------------------------|
| This movie was <br /> <b>AWESOME</b>!!! 10/10 :)   | HTML tags, punctuation, angka                | this movie was awesome        |

### Teknik Preprocessing

| Teknik               | Tujuan                              | Tools / Regex                          |
|---------------------|--------------------------------------|----------------------------------------|
| Lowercasing         | Seragamkan kapitalisasi              | `.lower()`                             |
| HTML Removal        | Hapus tag HTML                       | `re.sub(r'<.*?>', '', text)`           |
| Punctuation Removal | Hapus simbol tidak informatif        | `re.sub(r'[^a-z\s]', '', text)`        |
| Tokenization        | Pecah teks menjadi daftar kata       | `.split()` / `word_tokenize()`         |
| Stopword Removal    | Hapus kata umum (the, is, dll)        | `nltk.corpus.stopwords`                |

### 💻 Contoh
```python
import re
from nltk.corpus import stopwords

# Inisialisasi stopwords bahasa Inggris
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    """
    Pipeline preprocessing lengkap untuk teks ulasan.
    Output: string teks yang sudah dibersihkan
    """
    # Validasi input
    if not isinstance(text, str) or len(text.strip()) == 0:
        return ""

    # 1. Lowercasing
    text = text.lower()

    # 2. Hapus HTML tags
    text = re.sub(r'<.*?>', '', text)

    # 3. Hapus punctuation dan angka
    text = re.sub(r'[^a-z\s]', '', text)

    # 4. Tokenisasi
    tokens = text.split()

    # 5. Stopword removal
    tokens = [word for word in tokens if word not in stop_words and len(word) > 2]

    # 6. Gabungkan kembali token
    return ' '.join(tokens)

# Terapkan preprocessing ke dataset
df['clean_text'] = df['review'].apply(preprocess_text)
```

## Tahap 3: Text Representation — Mengubah Teks Menjadi Angka
### 🎯 Mengapa Representasi Numerik Penting?
Model machine learning (termasuk KNN, Logistic Regression, dll) hanya bisa memproses angka. Teks harus dikonversi menjadi vektor numerik.

### 🔍 Perbandingan Metode Representasi
| Metode                               | Cara Kerja                          | Kelebihan                              | Kekurangan                               | Cocok untuk                          |
|-------------------------------------|------------------------------------|----------------------------------------|------------------------------------------|-------------------------------------|
| Bag of Words (BoW)                  | Hitung frekuensi kemunculan kata    | Sederhana, cepat                       | Sensitif panjang dokumen, tanpa bobot    | Dataset kecil, baseline cepat        |
| TF-IDF                              | Bobot kata berdasarkan keunikan     | Menekankan kata informatif             | Mengabaikan urutan kata                  | ✅ Direkomendasikan untuk pemula     |
| Word Embeddings (Word2Vec/GloVe)    | Vektor dense berbasis konteks       | Menangkap makna semantik               | Perlu data besar untuk training          | Dataset >50k sampel                  |
| Transformer Embeddings (BERT)       | Contextual embeddings               | Akurasi sangat tinggi                  | Komputasi berat, kompleks                | Tidak untuk kompetisi waktu terbatas |

## Tahap 4: Model Klasifikasi untuk Teks — Pilihan & Perbandingan

### 🎯 Prinsip Pemilihan Model untuk NLP

Tidak ada satu model yang selalu paling baik untuk semua kasus.  
Pemilihan model dalam Natural Language Processing (NLP) harus disesuaikan dengan konteks dan kebutuhan permasalahan, antara lain:

- **Ukuran dataset**  
  Dataset kecil umumnya lebih cocok menggunakan model sederhana agar tidak terjadi overfitting dan proses pelatihan tetap stabil.

- **Waktu dan sumber daya komputasi**  
  Model yang kompleks membutuhkan waktu dan sumber daya lebih besar, sehingga pada kondisi dengan keterbatasan komputasi, model ringan menjadi pilihan yang lebih efisien.

- **Kemudahan interpretasi**  
  Pada beberapa kasus, kemampuan menjelaskan cara kerja dan keputusan model menjadi penting, sehingga model yang lebih transparan sering lebih diutamakan.

- **Kebutuhan dan batasan tugas**  
  Pemilihan model juga dipengaruhi oleh aturan, spesifikasi, atau tujuan tertentu dari tugas yang dikerjakan, termasuk jenis algoritma yang dianjurkan atau diwajibkan.

### 🔍 Perbandingan Model Klasifikasi Teks
| Model                | Kecepatan Training | Akurasi Tipikal | Kemudahan Implementasi | Kelebihan Utama                                      | Kekurangan Utama                                      |
|----------------------|--------------------|-----------------|------------------------|-----------------------------------------------------|------------------------------------------------------|
| Naive Bayes          | ⚡ Sangat cepat     | 75–85%          | ✅ Sangat mudah        | Robust untuk teks, tidak sensitif terhadap noise    | Asumsi independensi kata kurang realistis            |
| Logistic Regression  | ⚡ Cepat            | 80–90%          | ✅ Mudah               | Akurasi baik, interpretabilitas tinggi              | Model linear, sulit menangkap pola kompleks          |
| SVM (Linear)         | Sedang             | 82–92%          | Sedang                 | Performa sangat baik untuk data teks                | Lambat untuk dataset berukuran besar                 |
| Decision Tree        | Cepat              | 70–80%          | ✅ Mudah               | Sangat mudah diinterpretasikan (visualisasi pohon)  | Rentan overfitting pada data teks berdimensi tinggi  |
| Random Forest        | Sedang             | 78–88%          | Mudah                  | Lebih robust karena ensemble                        | Interpretabilitas lebih rendah                       |
| KNN                 | 🐌 Lambat (O(n²))   | 70–82%          | ✅ Mudah               | Tidak memerlukan proses training                    | Sangat lambat pada dataset berukuran besar           |

**Contoh**
```python

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Daftar model
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Linear SVM": LinearSVC(),
    "Decision Tree": DecisionTreeClassifier(max_depth=20, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, random_state=42, n_jobs=-1
    ),
    "KNN": KNeighborsClassifier(n_neighbors=5, metric="cosine")
}

# Training 

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
```

## Tahap 5: Evaluasi Model — Mengukur Kualitas Prediksi
Evaluasi model bertujuan untuk menilai seberapa baik model dalam memprediksi kelas yang benar.
Dalam klasifikasi teks, akurasi saja tidak selalu cukup, terutama ketika distribusi kelas tidak seimbang (class imbalance).

### 🔍 Metrik Evaluasi Penting untuk Klasifikasi Teks
| Metrik    | Formula                          | Kapan Penting?                           | Interpretasi                                              |
|-----------|----------------------------------|------------------------------------------|-----------------------------------------------------------|
| Accuracy  | (TP + TN) / Total                | Dataset relatif seimbang                 | Proporsi prediksi yang benar secara keseluruhan           |
| Precision | TP / (TP + FP)                   | False positive mahal (mis. spam)         | Dari semua prediksi positif, berapa yang benar             |
| Recall    | TP / (TP + FN)                   | False negative mahal (mis. medis)        | Dari semua positif sebenarnya, berapa yang tertangkap     |
| F1-Score  | 2 × (Prec × Rec) / (Prec + Rec)  | Evaluasi menyeluruh                      | Keseimbangan antara precision dan recall                  |

### 🔍 Confusion Matrix
<img width="551" height="539" alt="image" src="https://github.com/user-attachments/assets/3bde694a-87f6-4c70-a5e0-9ae9eafa48c4" />

## Latihan Soal
### Klasifikasi Sentimen Ulasan Film
### Deskripsi Umum
Anda diberikan sebuah dataset berisi ulasan film dan label sentimen (positive dan negative).
Tugas Anda adalah membangun model klasifikasi sentimen teks menggunakan teknik Natural Language Processing (NLP) dan Machine Learning.Siswa memahami cara mengolah data teks dan membangun model klasifikasi sentimen sederhana menggunakan teknik Natural Language Processing (NLP).

**Dataset yang digunakan:**
[Dataset](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews/suggestions/code)

### Hasil yang Diharapkan
1. Model mampu memprediksi sentimen ulasan film
2. Siswa memahami bahwa akurasi saja tidak cukup
3. Siswa mampu menjelaskan proses kerja model secara sederhana