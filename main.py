import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.loader import CargadorDatos
from src.model.neural_net import construir_modelo
from src.model.train import Entrenador
from src.model.predict import Predictor
from src.visualization.plot_training import graficar_historial_entrenamiento
from src.visualization.plot_architecture import graficar_arquitectura_modelo
from src.visualization.plot_activations import visualizar_activaciones

def main():
    print("=" * 50)
    print("SISTEMA DE RED NEURONAL PARA PREDICCIÓN")
    print("=" * 50)
    
    print("\n[1] Cargando datos...")
    cargador = CargadorDatos(longitud_secuencia=30, tamano_prueba=0.2)
    (X_ent, y_ent), (X_pru, y_pru), procesador = cargador.obtener_datos()
    print(f"    Datos de entrenamiento: {X_ent.shape}")
    print(f"    Datos de prueba: {X_pru.shape}")
    
    print("\n[2] Construyendo modelo...")
    modelo = construir_modelo((X_ent.shape[1],))
    graficar_arquitectura_modelo(modelo)
    
    print("\n[3] Entrenando modelo...")
    entrenador = Entrenador(modelo)
    historial = entrenador.entrenar(
        X_ent, y_ent,
        X_pru, y_pru,
        epocas=40,
        tamano_lote=32
    )
    
    print("\n[4] Visualizando entrenamiento...")
    graficar_historial_entrenamiento(historial)
    
    print("\n[5] Visualizando activaciones...")
    muestra = X_pru[0]
    visualizar_activaciones(modelo, muestra, indice_capa=0)
    
    print("\n[6] Realizando predicción...")
    predictor = Predictor(modelo=modelo)
    prediccion = predictor.predecir_siguiente(X_pru[-1], procesador)
    print(f"    Predicción del siguiente valor: {prediccion:.4f}")
    
    print("\n[7] Guardando modelo...")
    entrenador.guardar_modelo("models/modelo_entrenado.h5")
    
    print("\n" + "=" * 50)
    print("PROCESO COMPLETADO")
    print("=" * 50)

if __name__ == "__main__":
    main()
