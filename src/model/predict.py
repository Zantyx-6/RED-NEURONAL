import tensorflow as tf
import numpy as np

class Predictor:
    def __init__(self, ruta_modelo=None, modelo=None):
        if modelo:
            self.modelo = modelo
        elif ruta_modelo:
            self.modelo = tf.keras.models.load_model(ruta_modelo)
        else:
            raise ValueError("Se debe proporcionar modelo o ruta_modelo.")

    def predecir(self, datos_entrada):
        if len(datos_entrada.shape) == 1:
            datos_entrada = datos_entrada.reshape(1, -1)
            
        prediccion = self.modelo.predict(datos_entrada)
        return prediccion

    def predecir_siguiente(self, ultima_secuencia, procesador):
        pred_escalada = self.predecir(ultima_secuencia)
        pred_original = procesador.transformar_inverso(pred_escalada)
        return pred_original[0][0]
