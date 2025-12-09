import tensorflow as tf
from tensorflow.keras import layers, models

def construir_modelo(forma_entrada):
    modelo = models.Sequential([
        layers.Input(shape=forma_entrada),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dense(32, activation='relu'),
        layers.Dense(1)
    ])
    
    modelo.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return modelo

if __name__ == "__main__":
    modelo = construir_modelo((30,))
    modelo.summary()
