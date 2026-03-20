
# Drive'ı Colab ortamına bağla
from google.colab import drive
drive.mount('/content/drive')


#KÜTÜPHANELER
import os
import cv2
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.callbacks import ReduceLROnPlateau

import matplotlib.pyplot as plt






#DOSYA YOLU
dataset_path = "/content/drive/MyDrive/fruits/train"







#GÖRSELLERİ OKUMA (VERİ HAZIRLAMA) VE PREPROCESSİNG (ÖN İŞLEME)

# Ayarlar
#Modelimiz tüm resimleri 128x128 piksel boyutuna ölçekleyecek
img_size = 128  # CNN input boyutu

# Görselleri ve etiketleri depolamak için listeler
images = [] # Tüm resimleri saklayacağımız boş liste
labels = [] # Her resmin hangi sınıfa ait olduğunu saklayacağımız boş liste

# Klasörleri gez
#train klasörü içindeki tüm klasörleri listeler. Modelin anlayacağı sınıf isimlerini içerir.
classes = sorted(os.listdir(dataset_path))  # Alfabetik sıraya koyar.
print("Sınıflar:", classes)

#Klasörleri ve Görselleri Döngü ile Okuma
for cls in classes:
    cls_path = os.path.join(dataset_path, cls)
    for file in os.listdir(cls_path):
      if file.lower().endswith(('.png','.jpg','.jpeg')):
        img_path = os.path.join(cls_path, file)

        #Görseli okuma ve renk formatını değiştirme
        img = cv2.imread(img_path) #resmi BGR formatında okur
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) #BGR → RGB

            img = cv2.resize(img, (img_size, img_size)) #Görüntüyü yeniden boyutlandırma. 128x128. CNN katmanları sabit boyut ister
            images.append(img) #normalized, resize edilmiş görüntüler
            labels.append(cls) #resmin sınıf ismi ('apple', 'banana', vs.)

#CNN’ler numpy array veya tensor formatı ister.
# Numpy array'e çevir
X = np.array(images, dtype=np.float32) / 255.0 #(toplam_resim_sayısı, 128, 128, 3)
y = np.array(labels) #(toplam_resim_sayısı, )


#Sınıf İsmini Sayıya Çevirme
# Label encoding : string sınıf isimlerini (apple, banana, ...) sayıya çevirir
le = LabelEncoder()
y_encoded = le.fit_transform(y)

#one-hot encoding yapar
y_categorical = to_categorical(y_encoded, num_classes=len(classes))


print("X shape:", X.shape)
print("y shape:", y_categorical.shape)








#CNN MODEL MİMARİSİ
def create_cnn_model(input_shape=(128,128,3), num_classes=10):

    model = models.Sequential()

    model.add(layers.Input(shape=input_shape))

    # Block 1
    model.add(layers.Conv2D(32,(3,3),activation='relu',padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2,2)))

    # Block 2
    model.add(layers.Conv2D(64,(3,3),activation='relu',padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2,2)))

    # Block 3
    model.add(layers.Conv2D(128,(3,3),activation='relu',padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2,2)))
    model.add(layers.Dropout(0.3))

    # Global pooling
    model.add(layers.GlobalAveragePooling2D())

    # Dense
    model.add(layers.Dense(256,activation='relu'))
    model.add(layers.Dropout(0.3))

    model.add(layers.Dense(num_classes,activation='softmax'))


    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss=CategoricalCrossentropy(label_smoothing=0.05),
        metrics=['accuracy']
    )

    return model







# 10-FOLD CROSS VALİDATİON AND DATA AUGMENTATİON (VERİ ARTTIRMA)

# Stratified KFold (daha dengeli foldlar)
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

train_datagen = ImageDataGenerator(
    rotation_range=15,
    zoom_range=0.15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(zoom_range=0.05)

fold_no = 1
fold_accuracies = []

for train_index, val_index in skf.split(X, y_encoded):

    print("\n"+"="*50)
    print(f"Training Fold {fold_no}/10")
    print("="*50)

    X_train, X_val = X[train_index], X[val_index]
    y_train, y_val = y_categorical[train_index], y_categorical[val_index]

    # Model oluştur
    model = create_cnn_model(
        input_shape=(img_size,img_size,3),
        num_classes=len(classes)
    )



    checkpoint = ModelCheckpoint(
        f"/content/drive/MyDrive/fr_models/best_model_fold_{fold_no}.keras",
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )

    reduce_lr = ReduceLROnPlateau(
       monitor='val_loss',
       factor=0.3,
       patience=4,
       min_lr=1e-6,
       verbose=1
    )

    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True
    )

    history = model.fit(
        train_datagen.flow(X_train, y_train, batch_size=8),
        validation_data=val_datagen.flow(X_val, y_val, batch_size=8),
        epochs=70,
        callbacks=[checkpoint, early_stop,reduce_lr],
        verbose=1
    )

    best_acc = max(history.history['val_accuracy'])
    best_epoch = np.argmax(history.history['val_accuracy']) + 1

    print("-"*50)
    print(f"Fold {fold_no} Best Accuracy : {best_acc*100:.2f}%")
    print(f"Best Epoch : {best_epoch}")
    print("-"*50)

    fold_accuracies.append(best_acc)

    fold_no += 1


print("\n"+"="*60)
print("10-Fold Cross Validation Results")
print("="*60)

for i, acc in enumerate(fold_accuracies, 1):
    print(f"Fold {i}: {acc*100:.2f}%")

print("-"*60)
print(f"Average Accuracy: {np.mean(fold_accuracies)*100:.2f}%")
print("="*60)






#YÜZDELİK FOLD ACCURACY SONUÇ GRAFİĞİ

# Veriler
fold_numbers = np.arange(1, len(fold_accuracies)+1)
fold_percent = np.array(fold_accuracies) * 100
mean_acc = np.mean(fold_percent)

plt.figure()

# Bar grafik
bars = plt.bar(fold_numbers, fold_percent)

# Her barın üstüne değer yaz
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2,
             height,
             f"{height:.2f}%",
             ha='center', va='bottom')

# Ortalama çizgi
plt.axhline(mean_acc, linestyle='--',
            label=f"Average: {mean_acc:.2f}%")

# Grafik ayarları
plt.title("10-Fold Cross Validation Accuracy (%)")
plt.xlabel("Fold Number")
plt.ylabel("Accuracy (%)")
plt.xticks(fold_numbers)

plt.legend()
plt.grid(axis='y')

plt.tight_layout()
plt.show()