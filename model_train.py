import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Profesyonel Görünüm Ayarları
plt.style.use('ggplot')

class MedicalDiagnosisModel:
    def __init__(self, img_size=(224, 224), batch_size=32):
        self.img_size = img_size
        self.batch_size = batch_size
        self.model = self._build_architecture()
        
    def _build_architecture(self):
        """
        Transfer Learning (VGG16) tabanlı, tıbbi görüntüleme için optimize edilmiş mimari.
        """
        base_model = tf.keras.applications.VGG16(
            input_shape=(self.img_size[0], self.img_size[1], 3),
            include_top=False,
            weights='imagenet'
        )
        base_model.trainable = False  # Feature extraction aşaması için dondur
        
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.4),  # Overfitting önleme
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(1, activation='sigmoid')  # Binary Classification (Hasta/Sağlıklı)
        ])
        
        optimizer = optimizers.Adam(learning_rate=1e-4)
        model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy', 'AUC'])
        return model

    def data_pipeline(self, data_dir):
        """
        Gerçek zamanlı veri artırma (Data Augmentation) ve yükleme pipeline'ı.
        """
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
            validation_split=0.2
        )
        
        # Simülasyon: Gerçek klasör yoksa dummy veri oluşturur (Hata almamak için)
        if not os.path.exists(data_dir):
            print(f"[UYARI] '{data_dir}' bulunamadı. Mock data ile devam ediliyor.")
            return None, None

        train_generator = train_datagen.flow_from_directory(
            data_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='binary',
            subset='training'
        )
        
        validation_generator = train_datagen.flow_from_directory(
            data_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='binary',
            subset='validation'
        )
        return train_generator, validation_generator

    def train(self, train_data, val_data, epochs=20):
        if train_data is None:
            print("[HATA] Eğitim verisi yok.")
            return None

        callbacks_list = [
            callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
            callbacks.ModelCheckpoint('best_medical_model.h5', save_best_only=True),
            callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6)
        ]
        
        history = self.model.fit(
            train_data,
            epochs=epochs,
            validation_data=val_data,
            callbacks=callbacks_list
        )
        return history

    def visualize_performance(self, history):
        if history is None: return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Accuracy Grafiği
        ax1.plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
        ax1.plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
        ax1.set_title('Model Doğruluğu')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        
        # Loss Grafiği
        ax2.plot(history.history['loss'], label='Train Loss', color='orange', linewidth=2)
        ax2.plot(history.history['val_loss'], label='Val Loss', color='red', linewidth=2)
        ax2.set_title('Model Kaybı (Loss)')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    print("Sidal AI - Medical Imaging System v2.0 Başlatılıyor...")
    
    # Sistemi Başlat
    system = MedicalDiagnosisModel()
    system.model.summary()
    
    # Kullanım Örneği
    # train_gen, val_gen = system.data_pipeline('dataset/xray_images')
    # history = system.train(train_gen, val_gen)
    # system.visualize_performance(history)
