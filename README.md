# Red Neuronal - Sistema de Predicción

Sistema modular de red neuronal profunda para predicción de series temporales (tasas de cambio).

## Estructura del Proyecto

```
redNeuronal/
├── main.py                 # Orquestador principal
├── src/
│   ├── data/
│   │   ├── api_client.py   # Cliente API para datos
│   │   ├── preprocess.py   # Normalización y secuencias
│   │   └── loader.py       # Cargador de datos
│   ├── model/
│   │   ├── neural_net.py   # Arquitectura de la red
│   │   ├── train.py        # Entrenamiento
│   │   └── predict.py      # Predicciones
│   └── visualization/
│       ├── plot_training.py      # Gráficos de entrenamiento
│       ├── plot_architecture.py  # Arquitectura del modelo
│       └── plot_activations.py   # Visualización activaciones
├── tests/
│   ├── test_preprocess.py        # Tests preprocesamiento
│   ├── test_api_client.py        # Tests API (mocks HTTP)
│   ├── test_model_training.py    # Tests modelo (mock dataset)
│   └── test_integration.py       # Tests integración
└── diagrams/
    └── *.puml                    # Diagramas PlantUML
```

## Requisitos

```bash
pip install tensorflow numpy pandas scikit-learn matplotlib requests
```

## Ejecución

### Pipeline Completo
```bash
python main.py
```

### Solo Tests
```bash
python -m pytest tests/ -v
python -m pytest tests/test_integration.py -v
```

### Tests Individuales
```bash
python -m pytest tests/test_preprocess.py -v
python -m pytest tests/test_api_client.py -v
python -m pytest tests/test_model_training.py -v
```

## Arquitectura del Modelo

```
Input (30) → Dense(128, ReLU) → Dropout(0.3) → Dense(64, ReLU) → Dense(32, ReLU) → Dense(1)
```

| Capa | Neuronas | Activación |
|------|----------|------------|
| Entrada | 30 | - |
| Oculta 1 | 128 | ReLU |
| Dropout | - | 30% |
| Oculta 2 | 64 | ReLU |
| Oculta 3 | 32 | ReLU |
| Salida | 1 | Lineal |

## Decisiones de Diseño

### Modularidad
- **Separación de responsabilidades**: Cada módulo tiene una única responsabilidad
- **Clases independientes**: Fácil testing y mantenimiento
- **Inyección de dependencias**: Procesador se pasa al Predictor para inversión de escalado

### Preprocesamiento
- **MinMaxScaler**: Normalización [0,1] para mejor convergencia
- **Secuencias deslizantes**: Ventana de 30 valores para predecir el siguiente
- **División temporal**: 80% entrenamiento, 20% prueba (sin shuffle para series temporales)

### Modelo
- **Arquitectura profunda**: 3 capas ocultas con reducción progresiva (128→64→32)
- **Dropout 30%**: Regularización para evitar overfitting
- **MSE + MAE**: Pérdida cuadrática con métrica de error absoluto

### API
- **Datos sintéticos**: Fallback con Random Walk para garantizar funcionamiento
- **Manejo de errores**: Try-catch para APIs externas no confiables

## Diagramas

Los diagramas PlantUML están en `diagrams/`:
- `diagrama_clases.puml` - Diagrama de clases
- `diagrama_flujo.puml` - Flujo de entrenamiento y predicción
- `diagrama_arquitectura.puml` - Arquitectura del sistema

Para renderizar: [PlantUML Online](https://www.plantuml.com/plantuml/uml/)

## Salida Esperada

```
==================================================
SISTEMA DE RED NEURONAL PARA PREDICCIÓN
==================================================

[1] Cargando datos...
    Datos de entrenamiento: (776, 30)
    Datos de prueba: (194, 30)

[2] Construyendo modelo...
[3] Entrenando modelo...
[4] Visualizando entrenamiento...
[5] Visualizando activaciones...
[6] Realizando predicción...
    Predicción del siguiente valor: 1.1234

==================================================
PROCESO COMPLETADO
==================================================
```
