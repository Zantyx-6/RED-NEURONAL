import tensorflow as tf
from tensorflow.keras.utils import plot_model

def graficar_arquitectura_modelo(modelo, nombre_archivo='arquitectura_modelo.png'):
    print("Resumen del Modelo:")
    modelo.summary()
    
    try:
        plot_model(modelo, to_file=nombre_archivo, show_shapes=True, show_layer_names=True)
        print(f"Gráfico de arquitectura guardado en {nombre_archivo}")
    except ImportError:
        print("Graphviz no instalado. Omitiendo generación de imagen.")
    except Exception as e:
        print(f"No se pudo graficar la arquitectura: {e}")
