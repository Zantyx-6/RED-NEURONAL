import numpy as np
from src.data.api_client import ClienteAPI
from src.data.preprocess import ProcesadorDatos

class CargadorDatos:
    def __init__(self, longitud_secuencia=30, tamano_prueba=0.2):
        self.api = ClienteAPI()
        self.procesador = ProcesadorDatos(longitud_secuencia=longitud_secuencia)
        self.tamano_prueba = tamano_prueba
        self.longitud_secuencia = longitud_secuencia

    def obtener_datos(self):
        df = self.api.obtener_datos_historicos(dias=1000)
        tasas = df['tasa'].values

        tasas_escaladas = self.procesador.ajustar_transformar(tasas)
        X, y = self.procesador.crear_secuencias(tasas_escaladas)

        indice_division = int(len(X) * (1 - self.tamano_prueba))
        
        X_entrenamiento, X_prueba = X[:indice_division], X[indice_division:]
        y_entrenamiento, y_prueba = y[:indice_division], y[indice_division:]

        return (X_entrenamiento, y_entrenamiento), (X_prueba, y_prueba), self.procesador

if __name__ == "__main__":
    cargador = CargadorDatos()
    (X_ent, y_ent), (X_pru, y_pru), _ = cargador.obtener_datos()
    print(f"Formas Entrenamiento: X={X_ent.shape}, y={y_ent.shape}")
    print(f"Formas Prueba: X={X_pru.shape}, y={y_pru.shape}")
