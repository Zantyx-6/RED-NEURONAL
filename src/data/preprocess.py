import numpy as np
from sklearn.preprocessing import MinMaxScaler

class ProcesadorDatos:
    def __init__(self, longitud_secuencia=60):
        self.escalador = MinMaxScaler(feature_range=(0, 1))
        self.longitud_secuencia = longitud_secuencia

    def ajustar_transformar(self, datos):
        datos = np.array(datos).reshape(-1, 1)
        return self.escalador.fit_transform(datos)

    def transformar(self, datos):
        datos = np.array(datos).reshape(-1, 1)
        return self.escalador.transform(datos)

    def transformar_inverso(self, datos):
        return self.escalador.inverse_transform(datos)

    def crear_secuencias(self, datos):
        X, y = [], []
        for i in range(len(datos) - self.longitud_secuencia):
            X.append(datos[i:(i + self.longitud_secuencia), 0])
            y.append(datos[i + self.longitud_secuencia, 0])
        return np.array(X), np.array(y)

if __name__ == "__main__":
    datos = np.arange(100)
    procesador = ProcesadorDatos(longitud_secuencia=10)
    escalados = procesador.ajustar_transformar(datos)
    X, y = procesador.crear_secuencias(escalados)
    print(f"Forma X: {X.shape}, Forma y: {y.shape}")
