import os
import logging
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks, regularizers
from tensorflow.keras.applications import ResNet50
from sklearn.metrics import classification_report, roc_auc_score
import matplotlib.pyplot as plt

# Global Log Yapılandırması (Enterprise Standart)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("MedicalAI")

class MedicalAIConfig:
    """Model hiper-parametreleri ve sistem yapılandırması."""
    IMG_SIZE = (224, 224)
    BATCH_SIZE = 32
    EPOCHS = 50
    INITIAL_LR = 1e-4
    WEIGHT_DECAY = 1e-3
    VAL_SPLIT = 0.2

class MedicalDeepEngine:
    """
    Tıbbi görüntüleme (X-Ray, MRI) analizi için tasarlanmış derin öğrenme motoru.
    Mimaride ResNet50 Transfer Learning ve Fine-Tuning teknikleri kullanılmıştır.
    """
    def __init__(self, config=MedicalAIConfig()):
        self.config = config
        self.model = self._build_advanced_architecture()
        logger.info("Sidal AI - MedicalDeepEngine Mimarisi Başarıyla Kuruldu.")

    def _build_advanced_architecture(self):
        """ResNet50 tabanlı, özel ağırlıklı ve düzenlenmiş mimari yapısı."""
        base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(*self.config.IMG_SIZE, 3))
        
        # Son blokları Fine-Tuning için aktif hale getir
        for layer in base_model.layers[:-20]:
            layer.trainable = False

        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(1024, activation='relu', kernel_regularizer=regularizers.l2(self.config.WEIGHT_DECAY)),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(512, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(1, activation='sigmoid')  # Binary: Normal vs Abnormal
        ])

        model.compile(
            optimizer=optimizers.Adam(learning_rate=self.config.INITIAL_LR),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc'), tf.keras.metrics.Precision(name='precision')]
        )
        return model

    def get_data_pipeline(self, data_path):
        """Gelişmiş veri artırma ve normalizasyon pipeline'ı."""
        if not os.path.exists(data_path):
            logger.warning(f"Veri yolu '{data_path}' bulunamadı. Simüle edilmiş veri yükleniyor.")
            return None, None

        aug = tf.keras.preprocessing.image.ImageDataGenerator(
            rescale=1./255, rotation_range=40, width_shift_range=0.2,
            height_shift_range=0.2, shear_range=0.2, zoom_range=0.2,
            horizontal_flip=True, fill_mode='nearest', validation_split=self.config.VAL_SPLIT
        )
        
        train_gen = aug.flow_from_directory(
            data_path, target_size=self.config.IMG_SIZE, 
            batch_size=self.config.BATCH_SIZE, class_mode='binary', subset='training'
        )
        val_gen = aug.flow_from_directory(
            data_path, target_size=self.config.IMG_SIZE,
            batch_size=self.config.BATCH_SIZE, class_mode='binary', subset='validation'
        )
        return train_gen, val_gen

    def train_with_optimization(self, train_gen, val_gen):
        """Modelin akıllı geri çağırma (callback) mekanizmalarıyla eğitimi."""
        callbacks_list = [
            callbacks.EarlyStopping(patience=12, restore_best_weights=True, monitor='val_auc', mode='max'),
            callbacks.ReduceLROnPlateau(factor=0.2, patience=5, min_lr=1e-7, monitor='val_loss'),
            callbacks.ModelCheckpoint('sidal_med_ai_best.h5', save_best_only=True, monitor='val_auc', mode='max'),
            callbacks.CSVLogger('training_log.csv')
        ]
        
        return self.model.fit(
            train_gen, validation_data=val_gen,
            epochs=self.config.EPOCHS, callbacks=callbacks_list
        )

if __name__ == "__main__":
    engine = MedicalDeepEngine()
    engine.model.summary()
    logger.info("Sistem Hazır. Teşhis Analizi Başlatılabilir.")
