# 🍎 Fruit Classification with CNN

## 📌 Kullanılan Kütüphaneler

Bu projede görüntü işleme, veri hazırlama ve derin öğrenme modeli oluşturmak için çeşitli kütüphaneler kullanılmıştır.

- `os`, `cv2`, `numpy` → Görüntülerin okunması ve işlenmesi  
- `StratifiedKFold`, `LabelEncoder` → Veri setinin dengeli bölünmesi ve etiketlerin sayısal formata dönüştürülmesi  

**TensorFlow Keras:**
- `layers`, `models` → Model mimarisi oluşturma  
- `ImageDataGenerator` → Veri artırma (augmentation)  
- `EarlyStopping`, `ModelCheckpoint`, `ReduceLROnPlateau` → Eğitim kontrolü  
- `Adam`, `CategoricalCrossentropy` → Optimizasyon ve kayıp fonksiyonu  

---

## 🖼️ 1. Veri Hazırlama ve Ön İşleme (Preprocessing)

CNN modeline veri vermeden önce görüntüler uygun formata dönüştürülmüştür:

- Tüm görüntüler **128×128** boyutuna yeniden ölçeklendirilmiştir  
- Görseller `cv2` ile okunmuş ve **BGR → RGB** dönüşümü yapılmıştır  
- Görüntüler `images`, etiketler `labels` listesinde tutulmuştur  
- Veriler `NumPy` dizilerine çevrilmiş ve **normalize edilmiştir (0–1 aralığı)**  

**Etiket işlemleri:**
- `LabelEncoder` ile sayısallaştırılmış  
- `to_categorical` ile **one-hot encoding** uygulanmıştır  

➡️ Sonuç olarak:
- `X` → Görüntü verisi  
- `y` → Etiket verisi  

---

## 🧠 2. CNN Model Mimarisi

Model aşağıdaki katmanlardan oluşmaktadır:

- **3 adet Conv blok:**
  - `Conv2D + BatchNormalization + MaxPooling`
  - Özellik çıkarımı, stabil öğrenme ve boyut küçültme sağlar  

- **Dropout:**
  - Overfitting’i azaltır  

- **GlobalAveragePooling2D:**
  - Özellik haritalarını vektöre dönüştürür  

- **Dense(256) + Dropout(0.3):**
  - Sınıflandırma performansını artırır  

- **Çıkış katmanı:**
  - `Dense(num_classes, softmax)` → Sınıf olasılıklarını üretir  

**Model derleme:**
- Optimizer: `Adam (learning_rate=0.001)`  
- Loss: `CategoricalCrossentropy (label smoothing=0.05)`  

➡️ Küçük veri setlerinde overfitting’i azaltır ve doğruluğu artırır  

---

## 🔁 3. 10-Fold Cross Validation ve Data Augmentation

Model performansını güvenilir ölçmek için:

### ✅ Cross Validation
- **10-Fold StratifiedKFold** kullanılmıştır  
- Sınıf dağılımı korunur  
- Daha güvenilir sonuçlar elde edilir  

### ✅ Data Augmentation
- Eğitim verisine:
  - Rotation, zoom, kaydırma, flip uygulanmıştır  

- Validation verisine:
  - Hafif augmentation (`zoom_range=0.05`) uygulanmıştır  

➡️ Etkileri:
- Veri çeşitliliği artar  
- Train–validation farkı azalır  
- Model daha stabil öğrenir  

---

## ⚙️ 4. Eğitim Stratejileri

- **ModelCheckpoint:** En iyi modeli kaydeder  
- **EarlyStopping:** Overfitting’i önler  
- **ReduceLROnPlateau:** Learning rate’i otomatik düşürür  

➡️ Daha stabil ve verimli eğitim sağlar  

---

## 📊 Sonuç

- 10-Fold Cross Validation uygulanmıştır  

🎯 **Ortalama Doğruluk: %80.14**

➡️ Model, yapılan optimizasyonlar sonucunda başarılı bir performans elde etmiştir.

<p align="center">
  <img src="https://github.com/user-attachments/assets/c40c183b-37d0-4e79-8482-3d087fbbe1c0" width="500"/>
</p>

