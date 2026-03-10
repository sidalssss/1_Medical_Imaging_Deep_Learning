import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np

def create_xray_model():
    model = models.Sequential([
        # İlk Evrişim Katmanı
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)),
        layers.MaxPooling2D((2, 2)),
        
        # İkinci Evrişim Katmanı
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Üçüncü Evrişim Katmanı
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Tam Bağlantılı Katmanlar
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5), # Aşırı öğrenmeyi önlemek için
        layers.Dense(1, activation='sigmoid') # İkili sınıflandırma (Normal/Anormal)
    ])
    
    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    
    return model

if __name__ == "__main__":
    model = create_xray_model()
    model.summary()
    print("X-Ray Analiz Modeli Hazırlandı.")
