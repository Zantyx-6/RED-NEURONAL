import tensorflow as tf
import os

class Entrenador:
    def __init__(self, modelo):
        self.modelo = modelo

    def entrenar(self, X_ent, y_ent, X_val, y_val, epocas=40, tamano_lote=32):
        historial = self.modelo.fit(
            X_ent, y_ent,
            epochs=epocas,
            batch_size=tamano_lote,
            validation_data=(X_val, y_val),
            verbose=1
        )
        return historial

    def guardar_modelo(self, ruta="models/modelo.h5"):
        os.makedirs(os.path.dirname(ruta), exist_ok=True)
        self.modelo.save(ruta)
        print(f"Modelo guardado en {ruta}")
