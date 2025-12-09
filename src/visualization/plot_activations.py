import tensorflow as tf
from tensorflow.keras import models
import matplotlib.pyplot as plt
import numpy as np

def visualizar_activaciones(modelo, entrada_muestra, indice_capa=0):
    if len(entrada_muestra.shape) == 1:
        entrada_muestra = entrada_muestra.reshape(1, -1)
    
    capa_seleccionada = modelo.layers[indice_capa]
    modelo_parcial = models.Sequential(modelo.layers[:indice_capa + 1])
    
    activaciones = modelo_parcial.predict(entrada_muestra)
    
    print(f"Visualizando activaciones para capa: {capa_seleccionada.name}")
    print(f"Forma de activación: {activaciones.shape}")

    plt.figure(figsize=(12, 3))
    plt.imshow(activaciones, cmap='viridis', aspect='auto')
    plt.title(f"Activaciones para capa {indice_capa}: {capa_seleccionada.name}")
    plt.xlabel("Neurona")
    plt.ylabel("Muestra")
    plt.colorbar(label="Activación")
    plt.tight_layout()
    plt.show()

def visualizar_todas_las_capas(modelo, entrada_muestra):
    if len(entrada_muestra.shape) == 1:
        entrada_muestra = entrada_muestra.reshape(1, -1)
    
    capas_dense = [i for i, capa in enumerate(modelo.layers) if 'dense' in capa.name]
    
    fig, axes = plt.subplots(1, len(capas_dense), figsize=(4 * len(capas_dense), 3))
    if len(capas_dense) == 1:
        axes = [axes]
    
    for idx, capa_idx in enumerate(capas_dense):
        modelo_parcial = models.Sequential(modelo.layers[:capa_idx + 1])
        activaciones = modelo_parcial.predict(entrada_muestra, verbose=0)
        
        axes[idx].bar(range(activaciones.shape[1]), activaciones[0])
        axes[idx].set_title(f"Capa {capa_idx}: {modelo.layers[capa_idx].name}")
        axes[idx].set_xlabel("Neurona")
        axes[idx].set_ylabel("Activación")
    
    plt.tight_layout()
    plt.show()
