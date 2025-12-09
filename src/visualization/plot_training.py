import matplotlib.pyplot as plt

def graficar_historial_entrenamiento(historial):
    perdida = historial.history['loss']
    perdida_val = historial.history['val_loss']
    epocas = range(1, len(perdida) + 1)

    plt.figure(figsize=(10, 5))
    plt.plot(epocas, perdida, 'y', label='Pérdida entrenamiento')
    plt.plot(epocas, perdida_val, 'r', label='Pérdida validación')
    plt.title('Pérdida de entrenamiento y validación')
    plt.xlabel('Épocas')
    plt.ylabel('Pérdida')
    plt.legend()
    plt.grid(True)
    plt.show()

    if 'mae' in historial.history:
        mae = historial.history['mae']
        mae_val = historial.history['val_mae']
        plt.figure(figsize=(10, 5))
        plt.plot(epocas, mae, 'y', label='MAE entrenamiento')
        plt.plot(epocas, mae_val, 'r', label='MAE validación')
        plt.title('MAE de entrenamiento y validación')
        plt.xlabel('Épocas')
        plt.ylabel('MAE')
        plt.legend()
        plt.grid(True)
        plt.show()
