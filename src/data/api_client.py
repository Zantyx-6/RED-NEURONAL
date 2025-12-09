import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

class ClienteAPI:
    URL_BASE = "https://api.exchangerate.host"

    def __init__(self, moneda_base="USD", moneda_destino="EUR"):
        self.moneda_base = moneda_base
        self.moneda_destino = moneda_destino

    def obtener_tasa_actual(self):
        try:
            url = f"{self.URL_BASE}/latest"
            params = {"base": self.moneda_base, "symbols": self.moneda_destino}
            respuesta = requests.get(url, params=params)
            respuesta.raise_for_status()
            datos = respuesta.json()
            if "rates" in datos:
                return datos["rates"].get(self.moneda_destino)
            return None
        except requests.RequestException as e:
            print(f"Error al obtener tasa actual: {e}")
            return None

    def obtener_datos_historicos(self, dias=365):
        fecha_fin = datetime.now()
        fecha_inicio = fecha_fin - timedelta(days=dias)
        
        print(f"Generando datos sintéticos para {self.moneda_base}/{self.moneda_destino}")
        fechas = pd.date_range(start=fecha_inicio, end=fecha_fin)
        np.random.seed(42)
        pasos = np.random.normal(loc=0, scale=0.01, size=len(fechas))
        tasa_inicial = 1.1
        tasas = tasa_inicial * np.exp(np.cumsum(pasos))
        
        df = pd.DataFrame({
            "fecha": fechas,
            "tasa": tasas
        })
        return df

if __name__ == "__main__":
    cliente = ClienteAPI()
    tasa = cliente.obtener_tasa_actual()
    print(f"Tasa Actual: {tasa}")
    historial = cliente.obtener_datos_historicos(dias=10)
    print(historial.head())
